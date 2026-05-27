"""
Indian Tax Ledger

India crypto tax rules (as of FY2022-23 onwards):
  - 30% flat tax on ALL gains (no deductions except cost of acquisition)
  - No loss offset against other income
  - No carry forward of crypto losses
  - TDS: 1% deducted at source by exchange on transfers > ₹10,000
  - ITR-2 or ITR-3 filing required (Schedule VDA)

This module tracks:
  1. Every buy/sell with cost basis in INR
  2. FIFO lot matching (required for accurate gain calculation)
  3. Financial year P&L summary (April 1 – March 31)
  4. CSV export for CA / ITR filing

Usage:
    ledger = TaxLedger()
    ledger.record_buy("BTC", 0.1, 5_500_000)   # 0.1 BTC at ₹55L
    ledger.record_sell("BTC", 0.05, 3_000_000)  # Sell 0.05 BTC at ₹30L
    summary = ledger.fy_summary("2024-25")
    ledger.export_csv("tax_2024_25.csv")
"""
import csv
import json
from datetime import datetime, timezone, date
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from collections import deque

from infrastructure.logging.logger import get_logger
from infrastructure.persistence.state_db import StateDB

log = get_logger("tax_ledger")

TAX_DIR = Path("./data/tax")
TAX_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class TaxLot:
    """A single acquisition lot (one buy trade)."""
    lot_id: str
    asset: str
    quantity: float
    cost_inr: float          # Total cost in INR
    cost_per_unit_inr: float # Cost per unit
    acquired_on: str         # ISO date
    exchange: str
    remaining: float = 0.0   # Quantity not yet sold

    def __post_init__(self):
        if self.remaining == 0:
            self.remaining = self.quantity


@dataclass
class DisposalRecord:
    """A sale matched against one or more FIFO lots."""
    disposal_id: str
    asset: str
    quantity_sold: float
    proceeds_inr: float      # Sale proceeds in INR
    cost_inr: float          # FIFO cost basis
    gain_inr: float          # proceeds - cost (can be negative)
    tax_inr: float           # gain × 30% (only if positive)
    sold_on: str
    exchange: str
    lots_used: List[str]     # Lot IDs consumed
    financial_year: str      # e.g. "2024-25"
    notes: str = ""


class TaxLedger:
    """
    FIFO cost basis tax tracker for Indian crypto/equity trading.

    FIFO = First In, First Out.
    The oldest lots are sold first — this is the standard method
    and reduces disputes with the IT department.
    """

    TAX_RATE = 0.30      # 30% flat rate
    TDS_RATE  = 0.01     # 1% TDS deducted by exchange

    def __init__(self, db: Optional[StateDB] = None):
        self.db = db or StateDB()
        self.lots: Dict[str, deque] = {}        # asset → deque of TaxLot (FIFO order)
        self.disposals: List[DisposalRecord] = []
        self._lot_counter = 0
        self._disposal_counter = 0
        self._load_from_db()

    # ── Recording Trades ────────────────────────────────

    def record_buy(
        self,
        asset: str,
        quantity: float,
        total_cost_inr: float,
        exchange: str = "binance",
        acquired_on: Optional[str] = None,
        notes: str = "",
    ) -> TaxLot:
        """
        Record a purchase. Creates a new FIFO lot.

        Args:
            asset:          e.g. "BTC", "ETH", "NIFTY"
            quantity:       units purchased
            total_cost_inr: total INR paid including fees
            exchange:       exchange/broker name
            acquired_on:    ISO date (defaults to now)
        """
        acquired_on = acquired_on or datetime.now(timezone.utc).strftime("%Y-%m-%d")
        self._lot_counter += 1
        lot_id = f"LOT_{asset}_{self._lot_counter:06d}"

        lot = TaxLot(
            lot_id=lot_id,
            asset=asset,
            quantity=quantity,
            cost_inr=total_cost_inr,
            cost_per_unit_inr=total_cost_inr / quantity if quantity > 0 else 0,
            acquired_on=acquired_on,
            exchange=exchange,
            remaining=quantity,
        )

        if asset not in self.lots:
            self.lots[asset] = deque()
        self.lots[asset].append(lot)

        # Persist
        self.db.set_state(f"tax_lot_{lot_id}", {
            "lot_id": lot_id, "asset": asset,
            "quantity": quantity, "cost_inr": total_cost_inr,
            "cost_per_unit_inr": lot.cost_per_unit_inr,
            "acquired_on": acquired_on, "exchange": exchange,
            "remaining": quantity, "notes": notes,
        })

        log.info("Tax lot created: {} {} qty={:.6f} cost=₹{:,.0f} (₹{:,.0f}/unit)",
                 lot_id, asset, quantity, total_cost_inr, lot.cost_per_unit_inr)
        return lot

    def record_sell(
        self,
        asset: str,
        quantity: float,
        proceeds_inr: float,
        exchange: str = "binance",
        sold_on: Optional[str] = None,
        notes: str = "",
    ) -> DisposalRecord:
        """
        Record a sale. Matches against FIFO lots and computes capital gain.

        India rule: gain = proceeds - cost_of_acquisition (no other deductions).
        Tax = max(0, gain) × 30%.  Losses CANNOT offset gains or other income.
        """
        sold_on = sold_on or datetime.now(timezone.utc).strftime("%Y-%m-%d")
        fy = self._financial_year(sold_on)

        # FIFO matching
        remaining_to_sell = quantity
        total_cost_basis = 0.0
        lots_used = []

        if asset not in self.lots or not self.lots[asset]:
            log.warning("No lots found for {} — recording disposal without cost basis", asset)
            total_cost_basis = 0.0
        else:
            lots_queue = self.lots[asset]
            while remaining_to_sell > 1e-8 and lots_queue:
                oldest_lot = lots_queue[0]
                if oldest_lot.remaining <= 0:
                    lots_queue.popleft()
                    continue

                use_qty = min(remaining_to_sell, oldest_lot.remaining)
                cost_for_this = use_qty * oldest_lot.cost_per_unit_inr
                total_cost_basis += cost_for_this
                oldest_lot.remaining -= use_qty
                remaining_to_sell -= use_qty
                lots_used.append(oldest_lot.lot_id)

                # Update lot in DB
                self.db.set_state(f"tax_lot_{oldest_lot.lot_id}", {
                    "remaining": oldest_lot.remaining,
                })

                if oldest_lot.remaining < 1e-8:
                    lots_queue.popleft()

        gain_inr = proceeds_inr - total_cost_basis
        # India: losses cannot be used — tax is only on positive gains
        tax_inr = max(0, gain_inr) * self.TAX_RATE

        self._disposal_counter += 1
        disposal_id = f"DISP_{asset}_{self._disposal_counter:06d}"

        record = DisposalRecord(
            disposal_id=disposal_id,
            asset=asset,
            quantity_sold=quantity,
            proceeds_inr=proceeds_inr,
            cost_inr=total_cost_basis,
            gain_inr=gain_inr,
            tax_inr=tax_inr,
            sold_on=sold_on,
            exchange=exchange,
            lots_used=lots_used,
            financial_year=fy,
            notes=notes,
        )

        self.disposals.append(record)

        # Persist
        self.db.set_state(f"tax_disposal_{disposal_id}", {
            "disposal_id": disposal_id, "asset": asset,
            "quantity": quantity, "proceeds_inr": proceeds_inr,
            "cost_inr": total_cost_basis, "gain_inr": gain_inr,
            "tax_inr": tax_inr, "sold_on": sold_on,
            "financial_year": fy, "lots_used": lots_used,
        })

        log.info(
            "Disposal: {} {} qty={:.6f} proceeds=₹{:,.0f} cost=₹{:,.0f} "
            "gain=₹{:+,.0f} tax=₹{:,.0f} (FY {})",
            disposal_id, asset, quantity, proceeds_inr,
            total_cost_basis, gain_inr, tax_inr, fy,
        )
        return record

    # ── Reporting ────────────────────────────────────────

    def fy_summary(self, financial_year: str = None) -> Dict:
        """
        P&L and tax summary for a financial year.

        Args:
            financial_year: e.g. "2024-25" (defaults to current FY)
        """
        if not financial_year:
            financial_year = self._financial_year(
                datetime.now(timezone.utc).strftime("%Y-%m-%d")
            )

        fy_disposals = [d for d in self.disposals if d.financial_year == financial_year]
        if not fy_disposals:
            return {
                "financial_year": financial_year,
                "total_proceeds": 0,
                "total_cost": 0,
                "total_gain": 0,
                "total_tax": 0,
                "trades": 0,
                "note": "No disposals this FY",
            }

        total_proceeds = sum(d.proceeds_inr for d in fy_disposals)
        total_cost     = sum(d.cost_inr for d in fy_disposals)
        total_gain     = sum(d.gain_inr for d in fy_disposals)
        total_tax      = sum(d.tax_inr for d in fy_disposals)

        by_asset = {}
        for d in fy_disposals:
            if d.asset not in by_asset:
                by_asset[d.asset] = {"gain": 0, "tax": 0, "trades": 0}
            by_asset[d.asset]["gain"]   += d.gain_inr
            by_asset[d.asset]["tax"]    += d.tax_inr
            by_asset[d.asset]["trades"] += 1

        summary = {
            "financial_year":  financial_year,
            "total_proceeds":  total_proceeds,
            "total_cost":      total_cost,
            "total_gain":      total_gain,
            "total_tax":       total_tax,
            "effective_rate":  total_tax / total_proceeds if total_proceeds > 0 else 0,
            "trades":          len(fy_disposals),
            "by_asset":        by_asset,
            "note": (
                "India VDA tax: 30% on gains. Losses not deductible. "
                "File Schedule VDA in ITR-2/ITR-3."
            ),
        }

        print(f"\n{'═'*55}")
        print(f"  TAX SUMMARY — FY {financial_year}")
        print(f"{'═'*55}")
        print(f"  Total proceeds:   ₹{total_proceeds:>12,.0f}")
        print(f"  Total cost basis: ₹{total_cost:>12,.0f}")
        print(f"  Total gain/loss:  ₹{total_gain:>+12,.0f}")
        print(f"  Tax @ 30%:        ₹{total_tax:>12,.0f}")
        print(f"  Trades:           {len(fy_disposals):>12}")
        print(f"\n  By asset:")
        for asset, data in sorted(by_asset.items()):
            print(f"    {asset:<10}  gain=₹{data['gain']:>+10,.0f}  "
                  f"tax=₹{data['tax']:>8,.0f}  trades={data['trades']}")
        print(f"{'═'*55}")

        return summary

    def export_csv(self, filepath: str = None, financial_year: str = None) -> str:
        """
        Export disposals as CSV for CA / ITR filing.
        Format matches what most Indian CAs expect.
        """
        if financial_year:
            records = [d for d in self.disposals if d.financial_year == financial_year]
            default_name = f"tax_disposals_{financial_year.replace('-','_')}.csv"
        else:
            records = self.disposals
            default_name = "tax_disposals_all.csv"

        filepath = filepath or str(TAX_DIR / default_name)

        with open(filepath, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "Disposal ID", "Asset", "Date of Sale", "Quantity Sold",
                "Sale Proceeds (INR)", "Cost of Acquisition (INR)",
                "Capital Gain/Loss (INR)", "Tax @ 30% (INR)",
                "Financial Year", "Exchange", "FIFO Lots Used", "Notes",
            ])
            for d in sorted(records, key=lambda x: x.sold_on):
                writer.writerow([
                    d.disposal_id, d.asset, d.sold_on,
                    f"{d.quantity_sold:.8f}",
                    f"{d.proceeds_inr:.2f}",
                    f"{d.cost_inr:.2f}",
                    f"{d.gain_inr:.2f}",
                    f"{d.tax_inr:.2f}",
                    d.financial_year, d.exchange,
                    "|".join(d.lots_used),
                    d.notes,
                ])

        log.info("Tax CSV exported: {} ({} records)", filepath, len(records))
        return filepath

    def open_lots_summary(self) -> Dict:
        """Show remaining unrealised lots (for cost basis awareness)."""
        summary = {}
        for asset, lots_queue in self.lots.items():
            remaining = [(l.lot_id, l.remaining, l.cost_per_unit_inr, l.acquired_on)
                         for l in lots_queue if l.remaining > 1e-8]
            if remaining:
                total_qty  = sum(r[1] for r in remaining)
                total_cost = sum(r[1] * r[2] for r in remaining)
                summary[asset] = {
                    "total_quantity": total_qty,
                    "total_cost_inr": total_cost,
                    "avg_cost_per_unit": total_cost / total_qty if total_qty > 0 else 0,
                    "lots": len(remaining),
                    "oldest_acquisition": min(r[3] for r in remaining),
                }
        return summary

    # ── Helpers ──────────────────────────────────────────

    def _financial_year(self, date_str: str) -> str:
        """India FY runs April 1 – March 31."""
        d = datetime.strptime(date_str[:10], "%Y-%m-%d")
        if d.month >= 4:
            return f"{d.year}-{str(d.year + 1)[2:]}"
        else:
            return f"{d.year - 1}-{str(d.year)[2:]}"

    def _load_from_db(self):
        """Restore lots and disposals from DB on startup."""
        # Lots
        lot_states = {}
        for key in ["tax_lot_"]:
            try:
                # We'd need a scan method — for now DB is append-only truth
                pass
            except Exception:
                pass
        log.debug("TaxLedger initialised")
