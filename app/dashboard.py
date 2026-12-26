"""Smart Portfolio Optimizer: the screens. All calculations live in core/."""
import io
import logging
import os
from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, dash_table, dcc, html

from core import metrics, screener, simulation, treynor_black
from core.market_data import DataError, get_market, load_prices, check_dates
from core.optimizer import OptimisationError, PortfolioOptimizer, whole_shares
from core.universe import BENCHMARKS, DEFAULT_STOCKS, STOCKS, name, sector

log = logging.getLogger(__name__)
app = Dash(__name__, title="Smart Portfolio Optimizer")
server = app.server

GOALS = {"sharpe": "Maximum Sharpe ratio", "min_vol": "Minimum volatility",
         **{f"target_{t}": f"Target return of at least {t}%" for t in (6, 8, 10, 12, 15, 20)},
         "equal": "Equal weight"}
BLUE, GREEN, ORANGE, GREY = "#1f5fa8", "#2a7f62", "#c26a1b", "#7a8794"


# ---------- small helpers ----------

def fmt(value, kind="pct"):
    if value is None or not np.isfinite(value):
        return "n/a"
    return f"{value:.2%}" if kind == "pct" else f"{value:.2f}"


def loss(value):
    """A VaR as text; with a strong past average even a bad year can be a gain."""
    return fmt(value) if value > 0 else f"no loss (+{-value:.2%})"


def card(label, value):
    return html.Div([html.Span(label), html.B(value)], className="card")


def cards(pairs):
    return html.Div([card(k, v) for k, v in pairs], className="cards")


def message(text):
    return html.Div(text, className="message", role="alert")


def note(text):
    return html.Div(text, className="note")


def table(df, page_size=40):
    return dash_table.DataTable(
        data=df.to_dict("records"), columns=[{"name": c, "id": c} for c in df.columns], page_size=page_size,
        style_table={"overflowX": "auto"},
        style_cell={"textAlign": "right", "padding": "8px 10px", "fontFamily": "inherit", "fontSize": "14px"},
        style_cell_conditional=[{"if": {"column_id": c}, "textAlign": "left"}
                                for c in df.columns if df[c].dtype == object and c in
                                ("Stock", "Name", "Sector", "Strategy", "Holding")],
        style_header={"backgroundColor": "#f6f8fa", "fontWeight": "600", "border": "0"})


def chart(fig, title, x="", y="", height=380):
    fig.update_layout(title=title, xaxis_title=x, yaxis_title=y, template="plotly_white", height=height,
                      margin=dict(l=60, r=20, t=50, b=50), legend=dict(orientation="h", y=1.02, x=1, xanchor="right"))
    return dcc.Graph(figure=fig, config={"displayModeBar": False})


def solve(opt, goal):
    if goal == "sharpe":
        return opt.max_sharpe()
    if goal == "min_vol":
        return opt.min_volatility()
    if goal == "equal":
        return opt.equal_weight()
    return opt.target_return(int(goal.split("_")[1]) / 100)


def read_inputs(tickers, benchmark, start, end, rf):
    if not start or not end:
        raise DataError("Choose a start date and an end date.")
    market = get_market(tickers, benchmark, date.fromisoformat(start[:10]), date.fromisoformat(end[:10]))
    return market, (rf or 0) / 100


def period(market):
    return html.P(f"Based on {len(market.returns)} daily returns from {market.start:%d %b %Y} to "
                  f"{market.end:%d %b %Y}. Prices: Yahoo Finance, with dividends included.", className="muted")


# ---------- tabs ----------

def markowitz_tab(market, goal, rf, benchmark, capital):
    r = market.returns
    opt = PortfolioOptimizer(r, rf)
    w = solve(opt, goal)
    ret, vol, sr = opt.performance(w)
    weights = pd.Series(w, r.columns).sort_values(ascending=False)
    port = r @ w

    frontier = opt.efficient_frontier()
    f1 = go.Figure([
        go.Scatter(x=frontier["volatility"], y=frontier["return"], mode="lines", name="Efficient frontier",
                   line=dict(color=BLUE, width=3)),
        go.Scatter(x=np.sqrt(np.diag(opt.cov)), y=opt.mu, mode="markers+text", text=opt.names, name="Single stocks",
                   textposition="top center", marker=dict(color=GREY, size=8)),
        go.Scatter(x=[vol], y=[ret], mode="markers", name="Your portfolio",
                   marker=dict(color=ORANGE, size=16, symbol="star"))])
    f1.update_xaxes(tickformat=".0%")
    f1.update_yaxes(tickformat=".0%")

    f2 = go.Figure(go.Bar(x=weights.index, y=weights.values, marker_color=BLUE,
                          text=[f"{v:.1%}" for v in weights], textposition="outside"))
    f2.update_yaxes(tickformat=".0%", range=[0, min(1.1, weights.max() * 1.2)])
    by_sector = weights.groupby(sector).sum().sort_values()
    by_sector = by_sector[by_sector > 0]
    f3 = go.Figure(go.Bar(x=by_sector.values, y=by_sector.index, orientation="h", marker_color=GREEN,
                          text=[f"{v:.1%}" for v in by_sector], textposition="outside"))
    f3.update_xaxes(tickformat=".0%", range=[0, by_sector.max() * 1.2])
    roll = metrics.rolling_sharpe(port, rf)
    f4 = go.Figure(go.Scatter(x=roll.index, y=roll, line=dict(color=BLUE)))
    f4.add_hline(y=0, line_color=GREY, line_width=1)

    out = [
        html.H3(GOALS[goal]), period(market),
        cards([("Expected return (per year)", fmt(ret)), ("Volatility (per year)", fmt(vol)), ("Sharpe ratio", fmt(sr, "num"))]),
        note("The expected return is the average of past returns, and the weights were chosen with the same past data. "
             "Real future results are usually weaker."),
        chart(f1, "Risk and return", "Volatility per year", "Expected return per year", 440),
        chart(f2, "Portfolio weights", height=340), chart(f3, "Weight by sector", height=300),
    ]
    if capital and capital > 0:
        pos, cash = whole_shares(weights, market.last_price[weights.index], float(capital))
        pos = pos[pos["weight"] > 0]
        out += [html.H3("Position sizes"),
                html.P(f"Whole shares for ${capital:,.0f} at the last closing price. Left in cash: ${cash:,.2f}. "
                       "Trading costs are not included.", className="muted"),
                table(pd.DataFrame({"Stock": pos.index, "Name": [name(t) for t in pos.index],
                                    "Target weight": pos["weight"].map("{:.1%}".format),
                                    "Last price": pos["price"].map("${:,.2f}".format), "Shares": pos["shares"],
                                    "Value": pos["value"].map("${:,.2f}".format)}))]
    out += [html.H3("Past performance and risk"),
            html.P(f"The information ratio compares the portfolio with {BENCHMARKS[benchmark]}. "
                   "VaR and CVaR are one-day losses from the actual past returns.", className="muted"),
            cards([(k, fmt(*v)) for k, v in metrics.summary(port, market.benchmark, rf).items()]),
            chart(f4, "Rolling Sharpe ratio (63 trading days)", height=320)]
    return out


def treynor_tab(market, rf, benchmark):
    index_name = BENCHMARKS[benchmark]
    stats = treynor_black.alpha_table(market.returns, market.benchmark, rf)
    n, k = len(stats), int(stats["significant"].sum())
    shown = pd.DataFrame({
        "Stock": stats.index, "Alpha per year": (stats["alpha"] * metrics.DAYS).map("{:.2%}".format),
        "Beta": stats["beta"].map("{:.2f}".format), "p-value": stats["p_value"].map("{:.3f}".format),
        "Residual volatility": np.sqrt(stats["resid_var"] * metrics.DAYS).map("{:.1%}".format),
        "Significant (p < 0.10)": np.where(stats["significant"], "Yes", "No")})
    out = [html.H3("Treynor-Black active portfolio"), period(market),
           html.P(f"The model starts from {index_name} and moves money towards stocks whose alpha is statistically "
                  "significant. Each stock's share depends on its alpha divided by its residual variance.", className="muted"),
           table(shown)]
    if k == 0:
        return out + [note(f"None of these {n} stocks has a significant alpha, so the model's answer is to hold "
                           f"100% {index_name}.")]
    try:
        p = treynor_black.build(market.returns, market.benchmark, rf)
    except treynor_black.TreynorBlackError as exc:
        return out + [message(str(exc))]
    used = p.stock_weights[p.stock_weights != 0].sort_values(ascending=False)
    hold = pd.DataFrame({"Holding": [index_name] + [f"{t} ({name(t)})" for t in used.index],
                         "Weight": [f"{v:.1%}" for v in [p.index_weight, *used]]})
    out += [html.H3("Combined portfolio"), table(hold),
            cards([("Active part", fmt(p.active_weight)), ("Index part", fmt(p.index_weight)),
                   ("Sharpe ratio, index only", fmt(p.sharpe_index, "num")),
                   ("Sharpe ratio, combined", fmt(metrics.sharpe(p.returns, rf), "num")),
                   ("Realised return (per year)", fmt(metrics.realised_return(p.returns))),
                   ("Volatility (per year)", fmt(metrics.volatility(p.returns)))]),
            note(f"With {n} stocks tested at the 10% level, about {n * 0.1:.1f} would look significant by chance alone; "
                 f"{k} did here. The combined Sharpe ratio uses the same past data that chose the stocks. "
                 f"The model itself predicts {p.sharpe_combined:.2f}, because it assumes the stocks' own movements are unrelated.")]
    if p.index_weight < 0 or (used < 0).any():
        out.append(note("Negative weights are short positions, and a stock weight above 100% needs borrowed money. "
                        "Many investors could not hold this portfolio."))
    return out


def screener_tab(start, end):
    s, e = date.fromisoformat(start[:10]), date.fromisoformat(end[:10])
    check_dates(s, e)
    # Always today's value picture, whatever period the other tabs study.
    today = date.today()
    close, dividends = load_prices(today - timedelta(days=380), today)
    d = screener.screen(close, dividends)

    def show(col, f):
        return [f.format(v) if pd.notna(v) else "n/a" for v in d[col]]
    shown = pd.DataFrame({
        "Stock": d.index, "Name": d["name"], "Sector": d["sector"], "Value score": show("score", "{:.0f}"),
        "P/E": show("pe", "{:.1f}"), "P/B": show("pb", "{:.1f}"), "Dividend yield": show("dividend_yield", "{:.2%}"),
        "Factors": [f"{v} of 3" for v in d["factors_used"]], "Accounts to": d["period_end"].fillna("n/a")})
    return [html.H3("Value screener"),
            html.P(f"All {len(d)} stocks, ranked from cheapest (100) to most expensive (0) at the close on "
                   f"{close.index[-1]:%d %b %Y}. The score is the average rank on earnings yield, book yield and "
                   "dividend yield. The dates and stocks chosen on the left do not change it.", className="muted"),
            note("This shows only how cheap a stock is compared with the others here. It is not a recommendation to buy or sell: "
                 "a stock can be cheap for good reasons."),
            table(shown),
            html.P("Earnings (last 12 months) and book value come from company filings at the SEC. Dividends are those paid in the "
                   "last 12 months, including special ones. P/E is n/a for a loss and P/B for negative book value. "
                   "A stock needs at least two factors for a score.", className="muted")]


def monte_carlo_tab(market, goal, rf):
    w = solve(PortfolioOptimizer(market.returns, rf), goal)
    final = simulation.simulate(market.returns, w)
    d = simulation.describe(final)
    fig = go.Figure(go.Histogram(x=final, nbinsx=60, marker_color=BLUE))
    fig.add_vline(x=1, line_dash="dot", line_color=GREY, annotation_text="Start")
    fig.add_vline(x=d["median"], line_dash="dash", line_color=ORANGE, annotation_text="Median")
    return [html.H3(f"Monte Carlo: {GOALS[goal]}"), period(market),
            html.P(f"{len(final):,} possible values of $1 after one year.", className="muted"),
            cards([("Mean value", f"${d['mean']:.2f}"), ("Median value", f"${d['median']:.2f}"),
                   ("95% of outcomes", f"${d['low']:.2f} to ${d['high']:.2f}"),
                   ("1-year VaR 95% (loss)", loss(d["var95"])), ("1-year VaR 99% (loss)", loss(d["var99"])),
                   ("Chance of a loss", f"{d['p_loss']:.1%}"), ("Chance of gaining over 20%", f"{d['p_gain20']:.1%}")]),
            chart(fig, "Value of $1 after one year", "Final value ($)", "Number of outcomes"),
            note("The simulation assumes that daily returns follow a normal distribution and that the past average return "
                 "continues. Real markets have more extreme days, so losses can be larger than shown.")]


def compare_tab(market, goal, rf, benchmark):
    opt = PortfolioOptimizer(market.returns, rf)
    plans = {GOALS[g]: g for g in dict.fromkeys([goal, "sharpe", "min_vol", "equal"])}
    series = {label: market.returns @ solve(opt, g) for label, g in plans.items()}
    series[BENCHMARKS[benchmark]] = market.benchmark
    rows, fig = [], go.Figure()
    for (label, r), colour in zip(series.items(), [BLUE, GREEN, ORANGE, "#7d4f9e", GREY]):
        var, cvar = metrics.var_cvar(r)
        rows.append({"Strategy": label, "Realised return": fmt(metrics.realised_return(r)),
                     "Volatility": fmt(metrics.volatility(r)), "Sharpe ratio": fmt(metrics.sharpe(r, rf), "num"),
                     "Max drawdown": fmt(metrics.max_drawdown(r)), "1-day VaR 95%": fmt(var), "1-day CVaR 95%": fmt(cvar)})
        fig.add_trace(go.Scatter(x=r.index, y=(1 + r).cumprod(), name=label, line=dict(color=colour)))
    fig = chart(fig, "", "", "Value of $1", 440)
    return [html.H3("Strategy comparison"), period(market), table(pd.DataFrame(rows)), html.H3("Growth of $1"), fig,
            note("Every optimised strategy was chosen with the same past data it is measured on, so it has an unfair advantage "
                 "over equal weight and the benchmark. This is not evidence that it will win in future.")]


# ---------- layout ----------

def layout():
    today = date.today()
    stocks = [{"label": f"{t} - {n}", "value": t} for t, (n, _) in STOCKS.items()]
    side = html.Div(className="side", children=[
        html.Label("Dates"),
        dcc.DatePickerRange(id="dates", start_date=today - timedelta(days=3 * 365), end_date=today,
                            max_date_allowed=today, display_format="DD MMM YYYY"),
        html.Label("Stocks", htmlFor="stocks"), dcc.Dropdown(stocks, DEFAULT_STOCKS, multi=True, id="stocks"),
        html.Label("Goal", htmlFor="goal"),
        dcc.Dropdown([{"label": v, "value": k} for k, v in GOALS.items()], "sharpe", id="goal", clearable=False),
        html.Label("Risk-free rate (% a year)"),
        dcc.Slider(0, 6, 0.25, value=3, id="rf", marks={i: str(i) for i in range(7)},
                   tooltip={"placement": "bottom", "always_visible": True}),
        html.Label("Benchmark", htmlFor="benchmark"),
        dcc.Dropdown([{"label": v, "value": k} for k, v in BENCHMARKS.items()], "SPY", id="benchmark", clearable=False),
        html.Label("Amount to invest ($)", htmlFor="capital"),
        dcc.Input(id="capital", type="number", value=10000, min=0, debounce=True),
        html.Button("Download Excel report", id="excel-button", className="main"),
        html.Div(id="excel-message"), dcc.Download(id="excel"),
    ])
    tabs = dcc.Tabs(id="tab", value="markowitz", children=[
        dcc.Tab(label="Markowitz", value="markowitz"), dcc.Tab(label="Treynor-Black", value="treynor"),
        dcc.Tab(label="Value screener", value="value"), dcc.Tab(label="Monte Carlo", value="monte"),
        dcc.Tab(label="Compare", value="compare")])
    return html.Div(className="page", children=[
        html.H1("Smart Portfolio Optimizer"),
        html.P("Portfolio construction and risk with real market prices. An educational project, not investment advice.",
               className="muted"),
        html.Div(className="layout", children=[side, html.Main([tabs, dcc.Loading(html.Div(id="content"), delay_show=300)])])])


app.layout = layout


# ---------- callbacks ----------

INPUTS = ["stocks", "goal", "rf", "benchmark", "capital"]


@app.callback(Output("content", "children"), Input("tab", "value"), Input("dates", "start_date"),
              Input("dates", "end_date"), *[Input(i, "value") for i in INPUTS])
def show(tab, start, end, tickers, goal, rf, benchmark, capital):
    try:
        if tab == "value":
            return screener_tab(start or "2000-01-01", end or "2000-01-02")
        market, rf = read_inputs(tickers, benchmark, start, end, rf)
        body = {"markowitz": lambda: markowitz_tab(market, goal, rf, benchmark, capital),
                "treynor": lambda: treynor_tab(market, rf, benchmark),
                "monte": lambda: monte_carlo_tab(market, goal, rf),
                "compare": lambda: compare_tab(market, goal, rf, benchmark)}[tab]()
        return [note(t) for t in market.notes] + body
    except (DataError, OptimisationError) as exc:
        return message(str(exc))
    except Exception:
        log.exception("Tab %s failed", tab)
        return message("Something went wrong on this page. Please try other stocks or dates.")


def excel_report(market, goal, rf, benchmark, capital):
    opt = PortfolioOptimizer(market.returns, rf)
    w = solve(opt, goal)
    ret, vol, sr = opt.performance(w)
    weights = pd.Series(w, market.returns.columns)
    pos, cash = whole_shares(weights, market.last_price, float(capital or 0))
    pos.insert(0, "name", [name(t) for t in pos.index])
    past = metrics.summary(market.returns @ w, market.benchmark, rf)
    info = {"Goal": GOALS[goal], "First return": market.start, "Last return": market.end,
            "Daily returns used": len(market.returns), "Risk-free rate": rf, "Benchmark": BENCHMARKS[benchmark],
            "Expected return (per year)": ret, "Volatility (per year)": vol, "Sharpe ratio": sr,
            "Amount to invest": capital or 0, "Left in cash": cash, "Price source": "Yahoo Finance",
            "Note": "Rates are decimals: 0.12 means 12%. Based on past data; not investment advice."}
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        pos.sort_values("weight", ascending=False).to_excel(writer, sheet_name="Portfolio", index_label="stock")
        pd.Series({k: v[0] for k, v in past.items()}, name="value").to_excel(writer, sheet_name="Performance", index_label="measure")
        pd.Series(info, name="value").to_excel(writer, sheet_name="Inputs", index_label="item")
        for sheet in writer.sheets.values():
            for column in sheet.columns:
                sheet.column_dimensions[column[0].column_letter].width = max(len(str(c.value or "")) for c in column[:20]) + 2
    return buffer.getvalue()


@app.callback(Output("excel", "data"), Output("excel-message", "children"), Input("excel-button", "n_clicks"),
              State("dates", "start_date"), State("dates", "end_date"), *[State(i, "value") for i in INPUTS],
              prevent_initial_call=True)
def download(_, start, end, tickers, goal, rf, benchmark, capital):
    try:
        market, rf = read_inputs(tickers, benchmark, start, end, rf)
        data = excel_report(market, goal, rf, benchmark, capital)
        return dcc.send_bytes(data, f"portfolio_{market.end:%Y%m%d}.xlsx"), None
    except (DataError, OptimisationError) as exc:
        return None, message(str(exc))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 8050)), debug=False)
