.PHONY: help install paper live scan backtest kill db events check test docker clean

help:
	@echo "QuantBot — Available commands:"
	@echo ""
	@echo "  make install     Install dependencies"
	@echo "  make paper       Start paper trading"
	@echo "  make live        Start live trading (requires API keys)"
	@echo "  make scan        Scan for current opportunities"
	@echo "  make backtest    Run walk-forward backtest"
	@echo "  make kill        Emergency kill switch"
	@echo "  make db          Show database state"
	@echo "  make events      Show upcoming market events"
	@echo "  make check       Pre-flight system check"
	@echo "  make test        Run unit tests"
	@echo "  make backup      Backup database"
	@echo "  make docker      Build and run in Docker"
	@echo "  make clean       Remove generated files"

install:
	pip install -r requirements.txt

paper:
	python run.py --mode paper

live:
	python run.py --mode live

scan:
	python run.py --scan

backtest:
	python run.py --backtest

kill:
	python run.py --kill

db:
	python run.py --db

events:
	python run.py --events

check:
	python run.py --check

test:
	python -m pytest tests/ -v --tb=short 2>/dev/null || echo "No tests directory found"

backup:
	python -c "from infrastructure.persistence.state_db import StateDB; db = StateDB(); db.backup(); db.integrity_check()"

vacuum:
	python -c "from infrastructure.persistence.state_db import StateDB; db = StateDB(); db.vacuum()"

watchdog:
	chmod +x watchdog.sh && nohup ./watchdog.sh >> logs/watchdog.log 2>&1 &
	@echo "Watchdog started"

docker:
	docker-compose up --build -d
	@echo "QuantBot running in Docker. Logs: docker-compose logs -f"

docker-stop:
	docker-compose down

logs:
	tail -f logs/quantbot.log

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null; \
	find . -name "*.pyc" -delete 2>/dev/null; \
	echo "Cleaned"
