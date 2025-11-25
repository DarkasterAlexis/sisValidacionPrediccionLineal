def format_float(x, ndigits=4):
    try:
        return f"{float(x):.{ndigits}f}"
    except Exception:
        return str(x)
