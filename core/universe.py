"""The stocks and benchmarks the app offers. Names and sectors are fixed here,
so nothing on screen depends on a slow or blocked lookup."""

STOCKS = {
    "AAPL": ("Apple", "Technology"),
    "MSFT": ("Microsoft", "Technology"),
    "NVDA": ("NVIDIA", "Technology"),
    "ORCL": ("Oracle", "Technology"),
    "CRM": ("Salesforce", "Technology"),
    "ADBE": ("Adobe", "Technology"),
    "AMD": ("AMD", "Technology"),
    "INTC": ("Intel", "Technology"),
    "QCOM": ("Qualcomm", "Technology"),
    "TXN": ("Texas Instruments", "Technology"),
    "GOOGL": ("Alphabet", "Communication Services"),
    "META": ("Meta Platforms", "Communication Services"),
    "JPM": ("JPMorgan Chase", "Financials"),
    "BAC": ("Bank of America", "Financials"),
    "GS": ("Goldman Sachs", "Financials"),
    "AXP": ("American Express", "Financials"),
    "V": ("Visa", "Financials"),
    "MA": ("Mastercard", "Financials"),
    "JNJ": ("Johnson & Johnson", "Health Care"),
    "UNH": ("UnitedHealth", "Health Care"),
    "PFE": ("Pfizer", "Health Care"),
    "MRK": ("Merck", "Health Care"),
    "ABBV": ("AbbVie", "Health Care"),
    "LLY": ("Eli Lilly", "Health Care"),
    "WMT": ("Walmart", "Consumer Staples"),
    "COST": ("Costco", "Consumer Staples"),
    "PG": ("Procter & Gamble", "Consumer Staples"),
    "KO": ("Coca-Cola", "Consumer Staples"),
    "HD": ("Home Depot", "Consumer Discretionary"),
    "MCD": ("McDonald's", "Consumer Discretionary"),
    "XOM": ("Exxon Mobil", "Energy"),
    "CVX": ("Chevron", "Energy"),
    "CAT": ("Caterpillar", "Industrials"),
    "BA": ("Boeing", "Industrials"),
    "GE": ("GE Aerospace", "Industrials"),
}

# Index funds, because their prices include reinvested dividends in the same way
# as the stock prices. The plain index levels (e.g. ^GSPC) leave dividends out,
# which would make every stock's alpha look better than it was.
BENCHMARKS = {
    "SPY": "S&P 500 (SPY fund)",
    "QQQ": "Nasdaq-100 (QQQ fund)",
    "DIA": "Dow Jones (DIA fund)",
    "IWM": "Russell 2000 (IWM fund)",
}

DEFAULT_STOCKS = ["AAPL", "MSFT", "JPM", "JNJ", "XOM", "WMT"]


def name(ticker):
    return STOCKS[ticker][0]


def sector(ticker):
    return STOCKS[ticker][1]
