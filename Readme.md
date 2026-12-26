# Smart Portfolio Optimizer

An interactive dashboard that builds portfolios from real market prices and shows their risk. It covers 35 large US stocks and four benchmarks. Built with Python and Dash.

**Live demo:** https://portfolio.htetloveayeayemyat.io/ ([backup copy](https://smart-portfolio-optimizer-6p2z.onrender.com/) on free hosting, which can take a few minutes to wake up)

This is an educational project, not investment advice.

## What it does

| Tab | What you get |
|---|---|
| **Markowitz** | Efficient frontier; portfolios for maximum Sharpe ratio, minimum volatility, a target return or equal weight; weights by stock and sector; whole-share position sizes for an amount of money; return, drawdown, VaR and CVaR |
| **Treynor-Black** | Alpha, beta and p-value of each stock against the benchmark, and the active portfolio built from stocks with significant alpha (p < 0.10) |
| **Value screener** | All stocks ranked on earnings yield, book yield and dividend yield |
| **Monte Carlo** | 10,000 possible one-year outcomes, with VaR and the chance of a loss |
| **Compare** | Your goal against maximum Sharpe, minimum volatility, equal weight and the benchmark |

You can download the chosen portfolio as an Excel report.

## Methods

- **Returns:** daily, dividends included, 252 trading days a year. *Expected* return is the average daily return × 252. *Realised* return is compound growth.
- **Optimisation:** long-only and fully invested, solved with SciPy (SLSQP). If a target return cannot be reached, the app says so.
- **VaR and CVaR:** one-day historical losses, shown as positive numbers.
- **Treynor-Black:** active weights are proportional to alpha ÷ residual variance, with the beta adjustment. If no alpha is significant, the answer is 100% index.
- **Value score:** average rank from 0 to 100 on three yields. Earnings (last 12 months) and book value come from SEC filings, saved in `data/fundamentals.csv`.
- **Benchmarks:** index funds (SPY, QQQ, DIA, IWM), so dividends count for both the stocks and the benchmark.

## Limits

- Weights are chosen and measured on the same past data, so the results look better than an investor should expect. There is no out-of-sample test.
- The stock list was picked from today's large companies, which also flatters past returns.
- Monte Carlo assumes normally distributed daily returns and understates extreme losses.
- Treynor-Black can suggest short positions or borrowing, and some stocks look significant by chance.
- Visa and Exxon Mobil have no usable earnings figures in the SEC data feed, so they get no value score.
- Prices come from Yahoo Finance through the unofficial `yfinance` package. If it is unavailable the app shows an error; it never invents prices.

## Run it

Python 3.12 is needed.

```bash
git clone https://github.com/ayeayemyat-miso/smart-portfolio-optimizer
cd smart-portfolio-optimizer
pip install -r requirements.txt
python -m app.dashboard
```

Then open http://localhost:8050.

Tests: `pip install -r requirements-dev.txt`, then `python -m pytest`.
Refresh the SEC figures each quarter: `python tools/build_fundamentals.py`.

## Run it on a server (Docker)

For a server that already runs Docker and Traefik. No port is opened on the server itself; Traefik provides HTTPS.

```bash
cp .env.example .env      # set DOMAIN and the Traefik names
docker compose up -d --build
```

## Layout

- `core/`: prices, metrics, optimiser, Treynor-Black, simulation and screener
- `app/`: the screens
- `tests/`: checks against hand calculations, textbook formulas and failure cases
