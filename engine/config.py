"""
NSE F&O stock universe with sector mapping.
~200 stocks that are in the Futures & Options segment.
"""

MARKET_OPEN = "09:15"
MARKET_CLOSE = "15:30"
SESSION_MINUTES = 375  # 09:15 to 15:30
CANDLE_INTERVAL = 5    # 5-minute candles
CANDLES_PER_SESSION = SESSION_MINUTES // CANDLE_INTERVAL  # 75

# sector -> list of NSE symbols
SECTOR_STOCKS = {
    "Banking": [
        "HDFCBANK", "ICICIBANK", "SBIN", "KOTAKBANK", "AXISBANK",
        "INDUSINDBK", "BANKBARODA", "PNB", "FEDERALBNK", "IDFCFIRSTB",
        "BANDHANBNK", "AUBANK", "CANBK", "MANAPPURAM", "RBLBANK",
    ],
    "IT": [
        "TCS", "INFY", "WIPRO", "HCLTECH", "TECHM",
        "MPHASIS", "COFORGE", "PERSISTENT", "LTTS",
    ],
    "Pharma": [
        "SUNPHARMA", "DRREDDY", "CIPLA", "DIVISLAB", "APOLLOHOSP",
        "AUROPHARMA", "BIOCON", "LUPIN", "TORNTPHARM", "ALKEM",
        "LAURUSLABS", "IPCALAB", "ABBOTINDIA", "GLENMARK",
    ],
    "Auto": [
        "MARUTI", "M&M", "BAJAJ-AUTO", "HEROMOTOCO",
        "EICHERMOT", "ASHOKLEY", "BHARATFORG", "BALKRISIND", "MRF",
        "MOTHERSON", "TVSMOTOR", "BOSCHLTD", "EXIDEIND",
    ],
    "FMCG": [
        "HINDUNILVR", "ITC", "NESTLEIND", "BRITANNIA", "DABUR",
        "MARICO", "GODREJCP", "COLPAL", "TATACONSUM", "UBL", "PIIND",
    ],
    "Energy": [
        "RELIANCE", "ONGC", "BPCL", "IOC", "GAIL",
        "NTPC", "POWERGRID", "TATAPOWER", "ADANIGREEN", "ADANIENT",
        "COALINDIA", "IGL", "MGL", "PETRONET", "NHPC",
    ],
    "Metal": [
        "TATASTEEL", "HINDALCO", "JSWSTEEL", "VEDL", "COALINDIA",
        "NMDC", "SAIL", "NATIONALUM", "HINDCOPPER", "APLAPOLLO",
    ],
    "Finance": [
        "BAJFINANCE", "BAJAJFINSV", "SBILIFE", "HDFCLIFE", "ICICIPRULI",
        "CHOLAFIN", "MUTHOOTFIN", "SHRIRAMFIN", "LICHSGFIN", "RECLTD",
        "PFC", "CAMS", "CDSL",
    ],
    "Infra": [
        "ADANIPORTS", "DLF", "GODREJPROP", "OBEROIRLTY",
        "PRESTIGE", "ABB", "SIEMENS", "HAVELLS", "VOLTAS",
        "CUMMINSIND", "BEL", "HAL", "IRCTC",
    ],
    "Telecom": [
        "BHARTIARTL", "IDEA", "TTML",
    ],
    "Cement": [
        "ULTRACEMCO", "SHREECEM", "AMBUJACEM", "ACC", "RAMCOCEM",
        "DALBHARAT", "JKCEMENT",
    ],
    "Chemical": [
        "PIDILITIND", "SRF", "ATUL", "DEEPAKNTR", "NAVINFLUOR",
        "CLEAN", "FLUOROCHEM",
    ],
    "Realty": [
        "DLF", "GODREJPROP", "OBEROIRLTY", "PRESTIGE", "PHOENIXLTD",
        "BRIGADE",
    ],
    "Media": [
        "ZEEL",
    ],
    "Insurance": [
        "SBILIFE", "HDFCLIFE", "ICICIPRULI", "STARHEALTH", "NIACL",
    ],
}

def get_all_symbols():
    seen = set()
    symbols = []
    for sector, stocks in SECTOR_STOCKS.items():
        for s in stocks:
            if s not in seen:
                seen.add(s)
                symbols.append(s)
    return symbols

def get_symbol_sector():
    mapping = {}
    for sector, stocks in SECTOR_STOCKS.items():
        for s in stocks:
            if s not in mapping:
                mapping[s] = sector
    return mapping

ALL_SYMBOLS = get_all_symbols()
SYMBOL_SECTOR = get_symbol_sector()
