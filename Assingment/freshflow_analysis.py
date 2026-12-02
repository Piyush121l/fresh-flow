
import csv
import io
import time
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "outputs"
OUT_DIR.mkdir(exist_ok=True)

CANDIDATE_PATHS = [BASE_DIR / "freshflow_sales.csv", BASE_DIR / "dataset" / "freshflow_sales.csv"]
DATA_PATH = next((p for p in CANDIDATE_PATHS if p.exists()), CANDIDATE_PATHS[0])

COLS = ["transaction_id", "day_index", "outlet_id", "product_code", "category_code",
        "quantity", "unit_price", "unit_cost", "discount_rate", "stock_before_units",
        "payment_code", "customer_rating"]
C = {name: i for i, name in enumerate(COLS)}          # column-name -> position

OUTLET_NAMES = {1: "Outlet A", 2: "Outlet B", 3: "Outlet C"}
PRODUCT_NAMES = {1: "Orange Juice", 2: "Mango Juice", 3: "Apple Juice", 4: "Watermelon Juice",
                 5: "Banana Smoothie", 6: "Mixed Fruit Smoothie", 7: "Lemonade", 8: "Iced Tea"}
CATEGORY_NAMES = {1: "Juice", 2: "Smoothie", 3: "Lemonade", 4: "Tea"}
PAYMENT_NAMES = {1: "Cash", 2: "UPI", 3: "Card", 4: "Other digital"}
PRODUCT_TO_CATEGORY = {1: 1, 2: 1, 3: 1, 4: 1, 5: 2, 6: 2, 7: 3, 8: 4}

HIGH_DISCOUNT_THRESHOLD = 0.30
EXPECTED_ROWS = 5000

REPORT_LINES = []


def say(text=""):
    """Print and remember a line."""
    print(text)
    REPORT_LINES.append(str(text))


def section(title):
    say("\n" + "=" * 78)
    say(title)
    say("=" * 78)



DATA_DICTIONARY = [

    ("transaction_id", "Unique transaction identifier", "id", "positive integer, unique"),
    ("day_index", "Observation day", "day", "1-30"),
    ("outlet_id", "Outlet code", "code", "1=A, 2=B, 3=C"),
    ("product_code", "Product code", "code", "1-8 (see product dictionary)"),
    ("category_code", "Category code", "code", "1-4; must agree with product"),
    ("quantity", "Units sold", "units", "positive integer"),
    ("unit_price", "Selling price per unit", "INR", "> 0"),
    ("unit_cost", "Direct cost per unit", "INR", ">= 0"),
    ("discount_rate", "Discount fraction (0.15 = 15%)", "fraction", "0 to 1 inclusive"),
    ("stock_before_units", "Recorded stock before sale", "units", ">= 0"),
    ("payment_code", "Payment method", "code", "1=Cash 2=UPI 3=Card 4=Other digital"),
    ("customer_rating", "Customer rating (may be missing)", "stars", "1-5 or NaN"),
]


def print_data_dictionary():
    section("D1. DATA DICTIONARY")
    for n, m, u, a in DATA_DICTIONARY:
        say(f"{n:<20} | {m:<34} | {u:<8} | {a}")
    say("Products : " + "; ".join(f"{k}={v}" for k, v in PRODUCT_NAMES.items()))
    say("Categories: " + "; ".join(f"{k}={v}" for k, v in CATEGORY_NAMES.items()))
    say("Payments : " + "; ".join(f"{k}={v}" for k, v in PAYMENT_NAMES.items()))


# ----------------------------------------------------------------------------
# PHASE 1 - NumPy fundamentals demonstration (separate from the real data)
# ----------------------------------------------------------------------------
def phase1_numpy_basics_demo():
    section("PHASE 1 - ARRAY BASICS DEMO (small synthetic examples)")
    py_list = [1, 2, 3, 4]
    arr = np.array(py_list)
    say(f"list*2 = {py_list * 2}   vs   ndarray*2 = {arr * 2}   (vectorised arithmetic)")
    say(f"np.asarray on existing array returns same object: {np.asarray(arr) is arr}")
    say(f"arange(0,10,2)={np.arange(0, 10, 2)}  linspace(0,1,5)={np.linspace(0, 1, 5)}")
    say(f"zeros(3)={np.zeros(3)} ones(2)={np.ones(2)} full(2,7)={np.full(2, 7)}")
    say(f"eye(3) shape={np.eye(3).shape}")
    m = np.arange(12, dtype=np.float64).reshape(3, 4)
    say(f"matrix shape={m.shape} ndim={m.ndim} size={m.size} dtype={m.dtype} "
        f"itemsize={m.itemsize} nbytes={m.nbytes}")
    m32 = m.astype(np.float32)
    say(f"astype(float32): itemsize={m32.itemsize} nbytes={m32.nbytes} (half the memory)")
    # loadtxt demonstrated on CLEAN numeric text only (never on the messy file)
    clean = io.StringIO("1,10.5\n2,20.5\n3,30.5")
    say(f"np.loadtxt on clean example:\n{np.loadtxt(clean, delimiter=',')}")
    # genfromtxt missing-value behaviour test (required by section 4.3)
    messy = io.StringIO("id,val\n1,5.0\n2,\n3,7.0")
    test = np.genfromtxt(messy, delimiter=",", skip_header=1, ndmin=2)
    say(f"genfromtxt blank field -> NaN: {test.ravel()}  (shape {test.shape})")
    one_row = np.genfromtxt(io.StringIO("h1,h2\n1,2"), delimiter=",", skip_header=1, ndmin=2)
    say(f"single-row file stays 2-D with ndmin=2: shape={one_row.shape}")
    assert test.shape == (3, 2) and np.isnan(test[1, 1]) and one_row.shape == (1, 2)


# ----------------------------------------------------------------------------
# D3 / TASK A - LOADING AND PROFILING
# ----------------------------------------------------------------------------
def load_raw(path):
    """Load the numeric CSV with genfromtxt. Blank cells -> NaN. Always 2-D."""
    raw = np.genfromtxt(path, delimiter=",", skip_header=1, ndmin=2)
    raw.setflags(write=False)               # raw copy is read-only: cannot be overwritten silently
    return raw


def task_a_profile(raw):
    section("TASK A - DATA PROFILE")
    say(f"File          : {DATA_PATH.name}")
    say(f"Shape         : {raw.shape}  (rows, columns)")
    say(f"ndim / dtype  : {raw.ndim} / {raw.dtype}")
    say(f"Size / nbytes : {raw.size} elements / {raw.nbytes:,} bytes")
    assert raw.shape == (EXPECTED_ROWS, len(COLS)), "Row/column count is not as specified"
    say(f"[OK] exactly {EXPECTED_ROWS} data rows and {len(COLS)} columns loaded")
    say(f"Infinite values: {int(np.isinf(raw).sum())}   NaN values: {int(np.isnan(raw).sum())}")
    say(f"\n{'column':<20}{'missing':>8}{'min':>12}{'max':>12}{'mean':>12}{'median':>12}")
    for name, i in C.items():
        col = raw[:, i]
        say(f"{name:<20}{int(np.isnan(col).sum()):>8}{np.nanmin(col):>12.2f}{np.nanmax(col):>12.2f}"
            f"{np.nanmean(col):>12.2f}{np.nanmedian(col):>12.2f}")
    # identifier/category columns must be integer-valued BEFORE converting to int
    for name in ["transaction_id", "day_index", "outlet_id", "product_code", "category_code",
                 "payment_code"]:
        col = raw[:, C[name]]
        assert np.all(np.isfinite(col)) and np.all(col == np.floor(col)), f"{name} not integer-valued"
    say("[OK] id / code columns are finite and integer-valued -> safe to cast to int")


# ----------------------------------------------------------------------------
# PHASE 2 - SELECTION AND FILTERING DEMO
# ----------------------------------------------------------------------------
def phase2_selection(raw):
    section("PHASE 2 - SELECTING AND FILTERING RECORDS")
    say(f"First row            : {raw[0]}")
    say(f"Last row (-1)        : {raw[-1]}")
    say(f"Rows 10-12, cols 5-8 : \n{raw[10:13, 5:9]}")
    price = raw[:, C["unit_price"]]
    disc = raw[:, C["discount_rate"]]
    qty = raw[:, C["quantity"]]
    outlet = raw[:, C["outlet_id"]]
    product = raw[:, C["product_code"]]

    high_disc = (disc >= HIGH_DISCOUNT_THRESHOLD) & (disc <= 1)
    say(f"High-discount (>= {HIGH_DISCOUNT_THRESHOLD:.0%}, valid) transactions: {high_disc.sum()}")
    say(f"IDs: {raw[high_disc, C['transaction_id']].astype(int).tolist()}")
    bad_qty = qty <= 0
    say(f"Invalid quantity (<=0): {bad_qty.sum()}  IDs={raw[bad_qty, C['transaction_id']].astype(int)}")
    subset = (outlet == 2) & ((product == 1) | (product == 2))
    say(f"Outlet B & product in (1,2): {subset.sum()} rows;  NOT in subset (~): {(~subset).sum()}")
    idx = np.nonzero(bad_qty)[0]
    say(f"np.nonzero row positions of bad quantity: {idx}")
    say(f"Fancy indexing rows [0,5,10] unit_price: {price[[0, 5, 10]]}")
    tier = np.select([disc == 0, disc <= 0.10, disc <= 0.30], ["none", "low", "medium"], "high/invalid")
    lab, cnt = np.unique(tier, return_counts=True)
    say("np.select discount tiers: " + ", ".join(f"{a}={b}" for a, b in zip(lab, cnt)))
    label = np.where(qty >= 5, "bulk", "small")
    say(f"np.where bulk (qty>=5) vs small: {(label == 'bulk').sum()} / {(label == 'small').sum()}")


# ----------------------------------------------------------------------------
# D2 / TASK B & C - QUALITY FLAGS (masks only, raw never modified)
# ----------------------------------------------------------------------------
def build_quality_masks(raw):
    """Return dict of Boolean masks (True = rule violated) + suspicious masks."""
    col = lambda n: raw[:, C[n]]
    tid, day, outlet, prod, cat = col("transaction_id"), col("day_index"), col("outlet_id"), \
        col("product_code"), col("category_code")
    qty, price, cost, disc = col("quantity"), col("unit_price"), col("unit_cost"), col("discount_rate")
    stock, pay, rating = col("stock_before_units"), col("payment_code"), col("customer_rating")

    m = {}
    # --- duplicates: np.unique on the ID column only (not on whole rows)
    uid, inv, cnt = np.unique(tid, return_inverse=True, return_counts=True)
    m["duplicate_id"] = cnt[inv] > 1
    m["invalid_id"] = ~np.isfinite(tid) | (tid <= 0)
    m["invalid_day"] = ~np.isfinite(day) | (day < 1) | (day > 30)
    m["unknown_outlet"] = ~np.isin(outlet, [1, 2, 3])
    m["unknown_product"] = ~np.isin(prod, list(PRODUCT_TO_CATEGORY))
    m["unknown_payment"] = ~np.isin(pay, [1, 2, 3, 4])

    lookup = np.zeros(10, dtype=float)                       # product code -> expected category
    for p, c in PRODUCT_TO_CATEGORY.items():
        lookup[p] = c
    expected_cat = lookup[np.clip(prod.astype(int), 0, 9)]   # clip only to keep the index in range
    m["category_mismatch"] = (cat != expected_cat) & ~m["unknown_product"]

    m["bad_quantity"] = ~np.isfinite(qty) | (qty <= 0) | (qty != np.floor(qty))
    m["missing_price"] = np.isnan(price)
    m["bad_price"] = ~np.isnan(price) & (price <= 0)
    m["missing_cost"] = np.isnan(cost)
    m["bad_cost"] = ~np.isnan(cost) & (cost < 0)
    m["bad_discount"] = ~np.isfinite(disc) | (disc < 0) | (disc > 1)
    m["negative_stock"] = stock < 0
    m["missing_rating"] = np.isnan(rating)
    m["bad_rating"] = ~np.isnan(rating) & ((rating < 1) | (rating > 5))

    # --- suspicious but plausible (flag, do NOT delete)
    m["high_discount"] = ~m["bad_discount"] & (disc >= HIGH_DISCOUNT_THRESHOLD)
    m["zero_stock_sale"] = (stock == 0) & ~m["bad_quantity"]
    # high price: per-product IQR fence (a price that is high for ITS product)
    high_price = np.zeros(len(raw), dtype=bool)
    ok_price = ~m["missing_price"] & ~m["bad_price"] & ~m["unknown_product"]
    for p in PRODUCT_TO_CATEGORY:
        sel = ok_price & (prod == p)
        if sel.sum() > 10:
            q1, q3 = np.percentile(price[sel], [25, 75])
            high_price |= sel & (price > q3 + 3 * (q3 - q1))
    m["high_price"] = high_price
    return m, expected_cat


# Rules whose violation makes a row unsafe for money metrics -> excluded from analytic set
EXCLUDE_RULES = ["invalid_id", "invalid_day", "unknown_outlet", "unknown_product", "bad_quantity",
                 "missing_price", "bad_price", "missing_cost", "bad_cost", "bad_discount"]
# Rules that only flag (kept in the analytic set)
FLAG_ONLY_RULES = ["duplicate_id", "category_mismatch", "unknown_payment", "negative_stock",
                   "missing_rating", "bad_rating", "high_discount", "zero_stock_sale", "high_price"]

RULE_DISPOSITION = {
    "duplicate_id": "FLAG only - the copies differ in day/outlet/product/price, so they are different "
                    "sales that share an ID (ID collision), not exact copies. Both kept.",
    "invalid_id": "EXCLUDE",
    "invalid_day": "EXCLUDE (cannot place in trend)",
    "unknown_outlet": "EXCLUDE (cannot attribute revenue to an outlet)",
    "unknown_product": "EXCLUDE",
    "unknown_payment": "FLAG only (payment not used in money metrics)",
    "category_mismatch": "FLAG; product code trusted, corrected category stored in a separate array",
    "bad_quantity": "EXCLUDE (refund semantics unknown - not assumed)",
    "missing_price": "EXCLUDE from revenue & profit (no defensible imputation)",
    "bad_price": "EXCLUDE",
    "missing_cost": "EXCLUDE from the analytic set (profit unavailable; keeps one policy for all metrics)",
    "bad_cost": "EXCLUDE",
    "bad_discount": "EXCLUDE (discount >100% impossible)",
    "negative_stock": "FLAG only",
    "missing_rating": "KEEP; ratings use only valid values (never zero)",
    "bad_rating": "KEEP row; rating ignored in rating statistics",
    "high_discount": "FLAG & investigate - valid, kept",
    "zero_stock_sale": "FLAG & investigate - kept",
    "high_price": "FLAG & investigate - valid, kept",
}


def task_b_c_quality(raw, masks, expected_cat):
    section("TASK B / C & D2-D3 - INTEGRITY AUDIT AND CLEANING STRATEGY")
    say(f"{'rule':<20}{'rows flagged':>13}   disposition")
    for rule, mask in masks.items():
        say(f"{rule:<20}{int(mask.sum()):>13}   {RULE_DISPOSITION[rule]}")

    exclude = np.zeros(len(raw), dtype=bool)
    for r in EXCLUDE_RULES:
        exclude |= masks[r]
    any_flag = np.zeros(len(raw), dtype=bool)
    for r in masks:
        any_flag |= masks[r]
    total_violations = sum(int(m.sum()) for m in masks.values())
    say(f"\nTotal rule violations (a row can break several rules): {total_violations}")
    say(f"Unique rows with at least one flag                  : {int(any_flag.sum())}")
    say(f"Rows EXCLUDED from analytic set                     : {int(exclude.sum())}")
    say(f"Rows RETAINED in analytic set                       : {int((~exclude).sum())}")
    over = sum(1 for r in masks if masks[r].sum() > 0)
    say(f"Rules that fired at least once                      : {over} of {len(masks)}")

    # duplicate evidence
    tid = raw[:, C["transaction_id"]]
    dup_ids = np.unique(tid[masks["duplicate_id"]])
    say(f"\nDuplicate-ID evidence ({len(dup_ids)} colliding IDs):")
    for d in dup_ids:
        rows = raw[tid == d]
        same = np.array_equal(rows[0], rows[1], equal_nan=True)
        say(f"  ID {int(d)}: {len(rows)} rows, identical other fields? {same}")
        for r in rows:
            say(f"     day={int(r[1])} outlet={int(r[2])} product={int(r[3])} qty={r[5]:.0f} price={r[6]:.2f}")
    return exclude, any_flag


def build_clean_view(raw, masks, expected_cat, exclude):
    """Reproducible analytic arrays. raw is untouched; every array here is a COPY."""
    keep = ~exclude
    view = raw[keep].copy()                          # boolean indexing always returns a copy
    cat_clean = expected_cat[keep].copy()            # corrected category kept separately
    row_pos = np.nonzero(keep)[0]                    # trace back to the raw row number
    assert not np.shares_memory(view, raw)
    return view, cat_clean, row_pos


# ----------------------------------------------------------------------------
# D4 / TASK D - METRIC ENGINE
# ----------------------------------------------------------------------------
def safe_divide(num, den, fill=np.nan):
    """Element-wise num/den; where den == 0 (or NaN) return `fill`. No warnings, no inf."""
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)
    out = np.full(np.broadcast(num, den).shape, fill, dtype=float)
    np.divide(num, den, out=out, where=(den != 0) & np.isfinite(den))
    return out


def compute_metrics(a):
    """a = 2-D array of valid rows. Returns dict of aligned 1-D metric arrays."""
    if a.ndim != 2 or a.shape[1] != len(COLS):
        raise ValueError(f"expected 2-D array with {len(COLS)} columns, got shape {a.shape}")
    qty, price, cost, disc = a[:, C["quantity"]], a[:, C["unit_price"]], a[:, C["unit_cost"]], \
        a[:, C["discount_rate"]]
    gross = qty * price
    discount_amt = gross * disc
    net = gross - discount_amt
    cogs = qty * cost
    profit = net - cogs
    return {
        "gross_sales": gross, "discount_amount": discount_amt, "net_revenue": net, "cogs": cogs,
        "gross_profit": profit,
        "margin_pct": safe_divide(profit, net) * 100,
        "avg_selling_price": safe_divide(net, qty),
    }


def task_d_metrics(view):
    section("TASK D / D4 - METRIC ENGINE")
    mt = compute_metrics(view)
    n = len(view)
    tot_gross, tot_disc = mt["gross_sales"].sum(), mt["discount_amount"].sum()
    tot_net, tot_cogs, tot_gp = mt["net_revenue"].sum(), mt["cogs"].sum(), mt["gross_profit"].sum()
    say(f"Valid transactions (denominator)  : {n}")
    say(f"Gross sales                       : INR {tot_gross:,.2f}")
    say(f"Discount amount                   : INR {tot_disc:,.2f}")
    say(f"Net revenue                       : INR {tot_net:,.2f}")
    say(f"Cost of goods sold                : INR {tot_cogs:,.2f}")
    say(f"Gross profit (before opex)        : INR {tot_gp:,.2f}")
    say(f"Overall gross margin (GP/Net*100) : {tot_gp / tot_net * 100:.2f}%  <- NOT mean of row margins")
    say(f"Mean of row margins (for contrast): {np.mean(mt['margin_pct']):.2f}%  (do not report as overall)")
    say(f"Weighted discount % (disc/gross)  : {tot_disc / tot_gross * 100:.2f}%")
    say(f"Average transaction value (mean)  : INR {tot_net / n:,.2f}")
    say(f"Overall average selling price     : INR {tot_net / view[:, C['quantity']].sum():,.2f} per unit")
    return mt


# ----------------------------------------------------------------------------
# TASK E / PHASE 6 - GROUP COMPARISONS
# ----------------------------------------------------------------------------
def group_sum(codes, values, n_groups):
    """Sum `values` by integer code 1..n_groups using bincount (index 0 dropped)."""
    return np.bincount(codes.astype(int), weights=values, minlength=n_groups + 1)[1:]


def rank_table(title, names, revenue, profit, units, extra_counts=None):
    say(f"\n{title}")
    margin = safe_divide(profit, revenue) * 100
    say(f"{'name':<22}{'net revenue':>15}{'gross profit':>15}{'units':>9}{'margin%':>9}")
    order = np.argsort(-revenue)                   # argsort of negative -> descending
    for i in order:
        say(f"{names[i]:<22}{revenue[i]:>15,.0f}{profit[i]:>15,.0f}{units[i]:>9,.0f}{margin[i]:>9.1f}")
    say(f"  Rank by revenue      : " + " > ".join(names[i] for i in np.argsort(-revenue)))
    say(f"  Rank by gross profit : " + " > ".join(names[i] for i in np.argsort(-profit)))
    say(f"  Rank by units        : " + " > ".join(names[i] for i in np.argsort(-units)))
    say(f"  Best margin: {names[int(np.argmax(margin))]} ({margin.max():.1f}%) | "
        f"Lowest margin: {names[int(np.argmin(margin))]} ({margin.min():.1f}%)")
    return margin


def task_e_groups(view, cat_clean, mt):
    section("TASK E / PHASE 6 - OUTLET, PRODUCT AND CATEGORY COMPARISON")
    outlet, prod, qty = view[:, C["outlet_id"]], view[:, C["product_code"]], view[:, C["quantity"]]
    net, gp = mt["net_revenue"], mt["gross_profit"]
    res = {}

    o_rev, o_gp, o_u = group_sum(outlet, net, 3), group_sum(outlet, gp, 3), group_sum(outlet, qty, 3)
    o_names = np.array([OUTLET_NAMES[i] for i in (1, 2, 3)])
    rank_table("OUTLETS", o_names, o_rev, o_gp, o_u)
    res["outlet"] = (o_names, o_rev, o_gp, o_u)

    p_rev, p_gp, p_u = group_sum(prod, net, 8), group_sum(prod, gp, 8), group_sum(prod, qty, 8)
    p_names = np.array([PRODUCT_NAMES[i] for i in range(1, 9)])
    p_margin = rank_table("PRODUCTS", p_names, p_rev, p_gp, p_u)
    res["product"] = (p_names, p_rev, p_gp, p_u, p_margin)

    c_rev, c_gp, c_u = group_sum(cat_clean, net, 4), group_sum(cat_clean, gp, 4), group_sum(cat_clean, qty, 4)
    c_names = np.array([CATEGORY_NAMES[i] for i in range(1, 5)])
    rank_table("CATEGORIES (using corrected category)", c_names, c_rev, c_gp, c_u)

    # aligned outlet x product matrix (rows=outlet, cols=product)
    mat = np.zeros((3, 8))
    np.add.at(mat, (outlet.astype(int) - 1, prod.astype(int) - 1), net)
    assert np.isclose(mat.sum(), net.sum()), "matrix does not reconcile to total"
    say("\nOutlet x Product net revenue matrix (rows A,B,C | cols product 1-8):")
    say(np.array2string(np.round(mat), max_line_width=120))
    say(f"Column totals via axis=0: {np.round(mat.sum(axis=0))}")
    say(f"Row totals via axis=1   : {np.round(mat.sum(axis=1))}")
    res["matrix"] = mat

    top_units, top_gp = int(np.argmax(p_u)), int(np.argmax(p_gp))
    say("\nWhy highest volume may not be most profitable:")
    say(f"  Most units: {p_names[top_units]} ({p_u[top_units]:,.0f}); most gross profit: {p_names[top_gp]} "
        f"({p_gp[top_gp]:,.0f}). Profit = units x (price after discount - cost), so a cheap high-volume "
        f"product earns less per unit than a pricier lower-volume one.")
    gp_per_unit = safe_divide(p_gp, p_u)
    say("  Gross profit per unit: " + ", ".join(f"{n}={v:.1f}" for n, v in zip(p_names, gp_per_unit)))
    return res


# ----------------------------------------------------------------------------
# TASK F / PHASE 5 - DESCRIPTIVE STATISTICS
# ----------------------------------------------------------------------------
def describe(label, x):
    x = x[np.isfinite(x)]
    q1, q2, q3 = np.percentile(x, [25, 50, 75])
    mean, std = x.mean(), x.std(ddof=1)
    skew = np.mean(((x - mean) / x.std()) ** 3)
    say(f"{label:<22} n={len(x):<5} mean={mean:>9.2f} median={q2:>9.2f} std(s)={std:>8.2f} "
        f"std(p)={x.std():>8.2f} Q1={q1:>8.2f} Q3={q3:>8.2f} min={x.min():>8.2f} max={x.max():>8.2f} "
        f"ptp={np.ptp(x):>8.2f} skew={skew:>5.2f}")
    return q1, q3


def task_f_stats(view, mt):
    section("TASK F / PHASE 5 - DESCRIPTIVE STATISTICS")
    say("std(s)=sample (ddof=1), std(p)=population (ddof=0). skew>0 => long right tail.")
    net = mt["net_revenue"]
    describe("net_revenue / txn", net)
    describe("gross_profit / txn", mt["gross_profit"])
    describe("unit_price", view[:, C["unit_price"]])
    describe("quantity", view[:, C["quantity"]])
    describe("discount_rate", view[:, C["discount_rate"]])
    mean, med = net.mean(), np.median(net)
    say(f"\nMean transaction value {mean:.2f} vs median {med:.2f}: "
        f"{'mean > median -> right-skewed (a few big baskets pull the mean up)' if mean > med else 'mean <= median -> no right skew'}")
    say(f"quantile(0.9)={np.quantile(net, 0.9):.2f}  percentile(99)={np.percentile(net, 99):.2f}")
    counts, edges = np.histogram(net, bins=8)
    say("Histogram of net revenue per transaction:")
    for c, lo, hi in zip(counts, edges[:-1], edges[1:]):
        say(f"  {lo:>8.1f} - {hi:>8.1f} | {c:>5} {'#' * int(60 * c / counts.max())}")
    # weighted vs unweighted average price
    price, qty = view[:, C["unit_price"]], view[:, C["quantity"]]
    say(f"\nUnweighted mean price={price.mean():.2f}  vs quantity-weighted (np.average)="
        f"{np.average(price, weights=qty):.2f}")
    # ratings use only valid values
    r = view[:, C["customer_rating"]]
    valid = ~np.isnan(r) & (r >= 1) & (r <= 5)
    say(f"Customer rating: valid n={int(valid.sum())}, mean={np.nanmean(r[valid]):.3f}, "
        f"median={np.nanmedian(r[valid]):.1f}  (missing/invalid ignored, never set to 0)")


# ----------------------------------------------------------------------------
# TASK G / PHASE 7 - DAILY TREND
# ----------------------------------------------------------------------------
def task_g_daily(view, mt):
    section("TASK G / PHASE 7 - DAILY TREND (day_index 1-30)")
    day = view[:, C["day_index"]]
    rev = group_sum(day, mt["net_revenue"], 30)
    gp = group_sum(day, mt["gross_profit"], 30)
    txn = np.bincount(day.astype(int), minlength=31)[1:]
    change = np.diff(rev)
    pct = safe_divide(change, rev[:-1]) * 100
    pct = np.concatenate([[np.nan], pct])
    change = np.concatenate([[np.nan], change])
    k = 7
    ma = np.full(30, np.nan)
    ma[k - 1:] = np.convolve(rev, np.ones(k) / k, mode="valid")
    cum = np.cumsum(rev)
    z = (rev - rev.mean()) / rev.std(ddof=1)
    q1, q3 = np.percentile(rev, [25, 75])
    iqr_flag = (rev < q1 - 1.5 * (q3 - q1)) | (rev > q3 + 1.5 * (q3 - q1))
    unusual = (np.abs(z) > 2) | iqr_flag | (np.abs(np.nan_to_num(pct)) > 25)
    assert np.isclose(cum[-1], rev.sum())

    say(f"{'day':>3}{'txns':>6}{'revenue':>11}{'gross profit':>13}{'chg':>10}{'chg%':>8}{'MA7':>10}{'z':>6}  flag")
    for i in range(30):
        say(f"{i + 1:>3}{txn[i]:>6}{rev[i]:>11,.0f}{gp[i]:>13,.0f}{change[i]:>10,.0f}{pct[i]:>8.1f}"
            f"{ma[i]:>10,.0f}{z[i]:>6.2f}  {'REVIEW' if unusual[i] else ''}")
    say(f"\nBest day : {int(np.argmax(rev)) + 1} (INR {rev.max():,.0f}) | "
        f"Worst day: {int(np.argmin(rev)) + 1} (INR {rev.min():,.0f})")
    say(f"Days flagged for review (|z|>2, IQR fence, or |change|>25%): {[int(d) for d in np.nonzero(unusual)[0] + 1]}")
    say("Scope note: only 30 days -> no annual seasonality claims. Day-of-cycle (day mod 7) is shown only as "
        "an indicative pattern because the calendar start date is unknown.")
    cyc = np.array([rev[(np.arange(1, 31) % 7) == c].mean() for c in range(7)])
    say("Mean revenue by (day_index mod 7): " + ", ".join(f"{c}:{v:,.0f}" for c, v in enumerate(cyc)))

    with open(OUT_DIR / "daily_trend.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["day", "transactions", "net_revenue", "gross_profit", "change", "pct_change",
                    "moving_avg_7", "z_score", "review_flag"])
        for i in range(30):
            w.writerow([i + 1, txn[i], round(rev[i], 2), round(gp[i], 2), round(change[i], 2),
                        round(pct[i], 2), round(ma[i], 2), round(z[i], 3), int(unusual[i])])
    return dict(rev=rev, gp=gp, txn=txn, pct=pct, ma=ma, z=z, unusual=unusual)


# ----------------------------------------------------------------------------
# TASK H / PHASE 9 - DISCOUNT INVESTIGATION
# ----------------------------------------------------------------------------
def task_h_discounts(view, mt):
    section("TASK H - DISCOUNT BANDS (valid records)")
    disc, qty = view[:, C["discount_rate"]], view[:, C["quantity"]]
    net, gp = mt["net_revenue"], mt["gross_profit"]
    edges = [0.0, 0.0001, 0.0501, 0.1001, 0.1501, 0.2001, 0.3001, 1.0001]
    labels = ["0%", "5%", "10%", "15%", "20%", "25%", "30%+ (high)"]
    band = np.digitize(disc, edges) - 1
    say(f"{'band':<13}{'txns':>6}{'units':>8}{'avg qty':>9}{'net rev':>12}{'gross profit':>14}{'margin%':>9}")
    rows = []
    for b, lab in enumerate(labels):
        s = band == b
        n = int(s.sum())
        if n == 0:
            continue
        mg = safe_divide(gp[s].sum(), net[s].sum()) * 100
        say(f"{lab:<13}{n:>6}{qty[s].sum():>8.0f}{qty[s].mean():>9.2f}{net[s].sum():>12,.0f}"
            f"{gp[s].sum():>14,.0f}{float(mg):>9.1f}")
        rows.append((lab, n, qty[s].mean(), float(mg)))

    # correlations on aligned valid observations
    margin_row = mt["margin_pct"]
    ok = np.isfinite(disc) & np.isfinite(qty) & np.isfinite(margin_row)
    r_dq = np.corrcoef(disc[ok], qty[ok])[0, 1]
    r_dm = np.corrcoef(disc[ok], margin_row[ok])[0, 1]
    cov_dq = np.cov(disc[ok], qty[ok])[0, 1]
    say(f"\ncorr(discount, quantity)   = {r_dq:+.3f}   cov = {cov_dq:+.4f}")
    say(f"corr(discount, row margin) = {r_dm:+.3f}")

    # control for product mix: correlation within each product
    prod = view[:, C["product_code"]]
    within = []
    for p in range(1, 9):
        s = (prod == p) & ok
        within.append(np.corrcoef(disc[s], qty[s])[0, 1])
    say("Within-product corr(discount, quantity): " + ", ".join(f"P{p}={v:+.2f}" for p, v in enumerate(within, 1)))
    say(f"Average within-product corr = {np.mean(within):+.3f}")
    verdict_q = "essentially no" if abs(r_dq) < 0.1 else ("a weak" if abs(r_dq) < 0.3 else "a notable")
    say(f"\nInterpretation: there is {verdict_q} linear association between discount and quantity "
        f"(r={r_dq:+.2f}); deeper discounts are associated with lower margin (r={r_dm:+.2f}), which is "
        f"mostly arithmetic (a discount lowers revenue per unit while cost stays fixed).")
    say("Caveats: observational data - correlation is not causation. Discounts were not randomly assigned "
        "(selection bias); product, outlet and day may confound the relationship; the high-discount band is "
        "very small, so it is unreliable.")
    return dict(r_dq=r_dq, r_dm=r_dm, rows=rows, labels=labels)


# ----------------------------------------------------------------------------
# TASK I / PHASE 8 - ANOMALY REGISTER
# ----------------------------------------------------------------------------
REASON_CODES = {
    "R01": "Duplicate transaction ID", "R02": "Unknown outlet", "R03": "Category/product mismatch",
    "R04": "Quantity <= 0", "R05": "Missing unit price", "R06": "Negative/zero unit price",
    "R07": "Missing unit cost", "R08": "Negative unit cost", "R09": "Discount > 100%",
    "R10": "Invalid customer rating", "R11": "High price for product (IQR)", "R12": "High discount (>=30%)",
    "R13": "Zero stock before sale", "R14": "Net revenue outlier (IQR on valid rows)",
    "R15": "Extreme z-score on net revenue (|z|>3)", "R16": "Negative stock", "R17": "Unknown product / payment",
}
RULE_TO_CODE = {
    "duplicate_id": "R01", "unknown_outlet": "R02", "category_mismatch": "R03", "bad_quantity": "R04",
    "missing_price": "R05", "bad_price": "R06", "missing_cost": "R07", "bad_cost": "R08",
    "bad_discount": "R09", "bad_rating": "R10", "high_price": "R11", "high_discount": "R12",
    "zero_stock_sale": "R13", "negative_stock": "R16", "unknown_product": "R17", "unknown_payment": "R17",
}


def task_i_anomalies(raw, masks):
    section("TASK I / PHASE 8 - ANOMALY REGISTER")
    n = len(raw)
    # statistical flags computed on rows where money metrics are calculable
    calc_ok = ~(masks["missing_price"] | masks["bad_price"] | masks["bad_quantity"] | masks["bad_discount"])
    gross = raw[:, C["quantity"]] * raw[:, C["unit_price"]]
    net_all = gross * (1 - raw[:, C["discount_rate"]])
    cost_known = ~masks["missing_cost"] & ~masks["bad_cost"]
    gp_all = np.where(cost_known, net_all - raw[:, C["quantity"]] * raw[:, C["unit_cost"]], np.nan)

    base = calc_ok & ~masks["bad_cost"] & ~masks["missing_cost"] & ~masks["unknown_outlet"]
    # outliers are judged WITHIN each product (a 1,500 INR smoothie basket is normal for smoothies)
    prod_col = raw[:, C["product_code"]]
    iqr_flag = np.zeros(n, dtype=bool)
    z = np.zeros(n)
    for p in PRODUCT_TO_CATEGORY:
        sel = base & (prod_col == p)
        if sel.sum() < 20:
            continue
        q1, q3 = np.percentile(net_all[sel], [25, 75])
        iqr_flag |= sel & (net_all > q3 + 3.0 * (q3 - q1))          # 3xIQR = "far out" fence
        z[sel] = (net_all[sel] - net_all[sel].mean()) / net_all[sel].std(ddof=1)
    z_flag = base & (np.abs(z) > 3)
    fence_hi = float("nan")
    say("Statistical outliers are judged per product: net revenue > Q3 + 3xIQR (R14) or |z| > 3 (R15).")
    say(f"R14 flagged {int(iqr_flag.sum())} rows, R15 flagged {int(z_flag.sum())} rows "
        f"(a statistical outlier is NOT automatically an error - large baskets can be genuine).")

    all_masks = dict(masks)
    flag_rows = np.zeros(n, dtype=bool)
    reasons = [[] for _ in range(n)]
    for rule, code in RULE_TO_CODE.items():
        idx = np.nonzero(all_masks[rule])[0]
        for i in idx:
            if code not in reasons[i]:
                reasons[i].append(code)
    for i in np.nonzero(iqr_flag)[0]:
        reasons[i].append("R14")
    for i in np.nonzero(z_flag)[0]:
        reasons[i].append("R15")

    # estimated impact: use the larger of |net revenue| or |discount value| for ranking where calculable
    discount_value = np.where(calc_ok, gross * np.clip(raw[:, C["discount_rate"]], 0, 1), np.nan)
    impact = np.where(calc_ok, np.abs(net_all), np.nan)

    flagged = [i for i in range(n) if reasons[i]]
    # rows with calculable impact first (descending), then non-calculable ones
    flagged.sort(key=lambda i: (np.isnan(impact[i]), -(impact[i] if not np.isnan(impact[i]) else 0)))

    with open(OUT_DIR / "exception_register.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["priority", "transaction_id", "day", "outlet", "product", "reason_codes",
                    "reason_text", "net_revenue_est", "gross_profit_est", "impact_calculable"])
        for rank, i in enumerate(flagged, 1):
            r = raw[i]
            w.writerow([rank, int(r[0]), int(r[1]), int(r[2]), int(r[3]), "|".join(reasons[i]),
                        "; ".join(REASON_CODES[c] for c in reasons[i]),
                        "" if np.isnan(impact[i]) else round(net_all[i], 2),
                        "" if np.isnan(gp_all[i]) else round(gp_all[i], 2),
                        int(not np.isnan(impact[i]))])
    say(f"Flagged unique transactions: {len(flagged)}  -> saved to exception_register.csv")
    say("\nTop 15 priorities (largest calculable financial impact first):")
    say(f"{'#':>3}{'txn id':>9}{'day':>5}{'out':>4}{'prod':>5}{'net rev':>10}  reasons")
    for rank, i in enumerate(flagged[:15], 1):
        r = raw[i]
        nr = "n/a" if np.isnan(impact[i]) else f"{net_all[i]:.0f}"
        say(f"{rank:>3}{int(r[0]):>9}{int(r[1]):>5}{int(r[2]):>4}{int(r[3]):>5}{nr:>10}  {'|'.join(reasons[i])}")
    # reason-code frequency
    from collections import Counter
    cnt = Counter(c for rs in reasons for c in rs)
    say("\nReason-code frequency:")
    for code in sorted(cnt):
        say(f"  {code} {REASON_CODES[code]:<42} {cnt[code]}")
    return dict(flagged=flagged, reasons=reasons, n_flagged=len(flagged), counts=cnt,
                iqr_n=int(iqr_flag.sum()))


# ----------------------------------------------------------------------------
# TASK J / PHASE 9 - SCENARIOS
# ----------------------------------------------------------------------------
def task_j_scenarios(view, mt):
    section("TASK J - DISCOUNT SCENARIO ANALYSIS (scenario, NOT a forecast)")
    qty, price, cost = view[:, C["quantity"]], view[:, C["unit_price"]], view[:, C["unit_cost"]]
    disc0 = view[:, C["discount_rate"]]
    base_net, base_gp = mt["net_revenue"].sum(), mt["gross_profit"].sum()
    say(f"Same {len(view)} valid records used in every scenario. Baseline net revenue = {base_net:,.0f}, "
        f"gross profit = {base_gp:,.0f}")

    scen_rates = np.array([0.0, 0.05, 0.10, 0.15, 0.20])   # flat discount applied to every line
    k_values = np.array([0.0, 0.5, 1.0, 2.0])              # demand response: % qty change per 1 pp discount change
    say("\nDemand-response factor k is an ASSUMPTION: quantity x (1 + k x (new_rate - old_rate)); "
        "k=0 means quantities do not react.")

    # broadcasting: (scenarios, 1, 1) x (1, records) -> we build (n_k, n_s, n_records) cube
    rate = scen_rates[None, :, None]
    k = k_values[:, None, None]
    factor = np.clip(1 + k * (rate - disc0[None, None, :]), 0, None)
    q_new = qty[None, None, :] * factor
    net = q_new * price * (1 - rate)
    gp = net - q_new * cost
    net_tot, gp_tot = net.sum(axis=2), gp.sum(axis=2)                  # shape (n_k, n_s)
    assert net_tot.shape == (len(k_values), len(scen_rates))

    # sanity: flat-actual check reproduces baseline when rate == actual
    chk = (qty * price * (1 - disc0)).sum()
    np.testing.assert_allclose(chk, base_net)

    best = {}
    for ki, kv in enumerate(k_values):
        say(f"\nk = {kv}  ({'quantities held constant' if kv == 0 else f'+{kv}% qty per +1pp discount'})")
        say(f"{'flat disc':>10}{'net revenue':>14}{'chg%':>8}{'gross profit':>15}{'chg%':>8}")
        for si, sr in enumerate(scen_rates):
            dn = safe_divide(net_tot[ki, si] - base_net, base_net) * 100
            dg = safe_divide(gp_tot[ki, si] - base_gp, base_gp) * 100
            say(f"{sr:>10.0%}{net_tot[ki, si]:>14,.0f}{float(dn):>+8.1f}{gp_tot[ki, si]:>15,.0f}{float(dg):>+8.1f}")
        best[kv] = float(scen_rates[int(np.argmax(gp_tot[ki]))])
    say("\nGross-profit-maximising flat discount by assumed k: " +
        ", ".join(f"k={kv}: {v:.0%}" for kv, v in best.items()))
    say("Assumptions: flat discount on every line, unit price/cost unchanged, no cannibalisation, no "
        "competitor response, no capacity limits. Limitations: demand response is unobserved in this data, "
        "so k is hypothetical; 30 days only; gross profit excludes operating costs.")
    return dict(rates=scen_rates, ks=k_values, net=net_tot, gp=gp_tot, base_net=base_net, base_gp=base_gp, best=best)


# ----------------------------------------------------------------------------
# PHASE 10 - PIPELINE / ARRAY COMBINATION DEMO
# ----------------------------------------------------------------------------
def phase10_pipeline_demo(view, mt):
    section("PHASE 10 - COMBINING / SPLITTING ARRAYS")
    a = view[:6, :3]
    b = mt["net_revenue"][:6]
    say(f"hstack(ids/day/outlet, net_revenue): shape {np.hstack([a, b[:, None]]).shape}")
    say(f"vstack of two 3-row blocks: shape {np.vstack([a[:3], a[3:]]).shape}")
    say(f"concatenate axis=0: {np.concatenate([b[:3], b[3:]]).shape} | stack axis=1: {np.stack([b, b], axis=1).shape}")
    parts = np.array_split(mt["net_revenue"], 4)
    say(f"array_split into 4 chunks, sizes={[len(p) for p in parts]}; sum of chunk sums == total: "
        f"{np.isclose(sum(p.sum() for p in parts), mt['net_revenue'].sum())}")
    say(f"split(range(10),5) -> {[list(x) for x in np.split(np.arange(10), 5)]}")
    say(f"reshape/ravel/flatten/T/expand_dims/squeeze shapes: "
        f"{a.reshape(3, 6).shape}, {a.ravel().shape}, {a.flatten().shape}, {a.T.shape}, "
        f"{np.expand_dims(b, 1).shape}, {np.squeeze(np.expand_dims(b, 1)).shape}")
    say(f"cumprod([1.1]*3)={np.cumprod([1.1] * 3)} | log1p(100)={np.log1p(100):.3f} | sqrt(16)={np.sqrt(16)}")
    # matmul / einsum: revenue = qty x net-price vector, two ways
    qty, p_net = view[:, C["quantity"]], view[:, C["unit_price"]] * (1 - view[:, C["discount_rate"]])
    via_dot = qty @ p_net
    via_einsum = np.einsum("i,i->", qty, p_net)
    np.testing.assert_allclose(via_dot, via_einsum)
    np.testing.assert_allclose(via_dot, mt["net_revenue"].sum())
    say(f"matmul vs einsum vs vectorised net revenue all equal {via_dot:,.2f}")
    # seeded random simulation (synthetic demo only)
    rng = np.random.default_rng(42)
    sample = rng.choice(mt["net_revenue"], size=200, replace=False)
    say(f"seeded sample of 200 transactions: mean={sample.mean():.2f} vs population mean="
        f"{mt['net_revenue'].mean():.2f} (synthetic demonstration only)")
    say(f"isclose(0.1+0.2, 0.3) = {np.isclose(0.1 + 0.2, 0.3)};  clip example: {np.clip([-3, 4, 12], 0, 10)};  "
        f"round(2.567,1)={np.round(2.567, 1)}; maximum/minimum -> {np.maximum([1, 5], 3)}, {np.minimum([1, 5], 3)}")
    say(f"nan_to_num only when justified: {np.nan_to_num(np.array([1.0, np.nan]), nan=0.0)}  "
        f"(NOT used on ratings/prices in this project)")
    dt = np.datetime64("2026-01-01") + np.arange(3).astype("timedelta64[D]")
    say(f"datetime64/timedelta64 demo: {dt}  diff={np.diff(dt)}")


# ----------------------------------------------------------------------------
# TASK K / PHASE 11 - VALIDATION TESTS, DEBUGGING, OPTIMISATION
# ----------------------------------------------------------------------------
def task_k_validation(raw, view, mt):
    section("TASK K / PHASE 11 - VALIDATION TESTS")
    # 1) hand-calculated rows, written out in plain Python (independent of vectorised code)
    say("1) Hand-calculation vs NumPy for 5 sample rows:")
    say(f"{'row':>5}{'qty':>5}{'price':>8}{'cost':>7}{'disc':>6}{'gross':>10}{'net':>10}{'cogs':>9}{'GP':>10}{'ok':>5}")
    sample_idx = [0, 1, 2, 3, 4]
    for j in sample_idx:
        q, p, c, d = view[j, C["quantity"]], view[j, C["unit_price"]], view[j, C["unit_cost"]], view[j, C["discount_rate"]]
        g = q * p                        # hand calculation
        n = g - g * d
        cg = q * c
        gp = n - cg
        np.testing.assert_allclose([g, n, cg, gp], [mt["gross_sales"][j], mt["net_revenue"][j],
                                                      mt["cogs"][j], mt["gross_profit"][j]], rtol=1e-9)
        say(f"{j:>5}{q:>5.0f}{p:>8.2f}{c:>7.2f}{d:>6.2f}{g:>10.2f}{n:>10.2f}{cg:>9.2f}{gp:>10.2f}{'yes':>5}")
    # 2) tiny worked example with known answer
    toy = np.zeros((1, len(COLS)))
    toy[0, C["quantity"]], toy[0, C["unit_price"]], toy[0, C["unit_cost"]], toy[0, C["discount_rate"]] = 10, 100, 40, 0.2
    t = compute_metrics(toy)
    np.testing.assert_allclose([t["gross_sales"][0], t["net_revenue"][0], t["cogs"][0], t["gross_profit"][0],
                                t["margin_pct"][0]], [1000, 800, 400, 400, 50.0])
    say("2) Known example (10 x 100, 20% off, cost 40): gross 1000, net 800, COGS 400, GP 400, margin 50% -> PASS")
    # 3) NaN propagation
    nan_row = toy.copy()
    nan_row[0, C["unit_price"]] = np.nan
    assert np.isnan(compute_metrics(nan_row)["net_revenue"][0])
    say("3) NaN price -> NaN revenue (never silently 0) -> PASS")
    # 4) zero denominators
    with np.errstate(all="raise"):
        out = safe_divide(np.array([1.0, 2.0]), np.array([0.0, 4.0]))
    assert np.isnan(out[0]) and out[1] == 0.5
    zero_rev = toy.copy()
    zero_rev[0, C["discount_rate"]] = 1.0
    assert np.isnan(compute_metrics(zero_rev)["margin_pct"][0])
    say("4) Zero denominator (net revenue = 0) -> margin NaN, no warning/inf -> PASS")
    # 5) invalid shape
    try:
        compute_metrics(np.zeros(len(COLS)))
        raise AssertionError("1-D input should have been rejected")
    except ValueError:
        say("5) 1-D / wrong-shape input raises ValueError -> PASS")
    # 6) reconciliation tests
    np.testing.assert_allclose(mt["gross_sales"] - mt["discount_amount"], mt["net_revenue"])
    np.testing.assert_allclose(mt["net_revenue"] - mt["cogs"], mt["gross_profit"])
    assert np.all(np.isfinite(mt["net_revenue"])) and np.all(np.isfinite(mt["gross_profit"]))
    np.testing.assert_array_equal(np.sort(view[:, C["outlet_id"]].astype(int).clip(1, 3)).shape, (len(view),))
    say("6) gross - discount = net; net - COGS = profit; all analytic values finite -> PASS")
    # 7) raw data not modified
    assert not raw.flags.writeable
    try:
        raw[0, 0] = -1
        raise AssertionError("raw was writable")
    except ValueError:
        say("7) Raw array is read-only - cannot be overwritten silently -> PASS")
    # group totals reconcile
    o = group_sum(view[:, C["outlet_id"]], mt["net_revenue"], 3).sum()
    np.testing.assert_allclose(o, mt["net_revenue"].sum())
    say("8) Outlet totals reconcile to grand total -> PASS")

    # Debugging demonstrations
    say("\nDEBUGGING / DOCUMENTED BUG FIX")
    col = raw[:, C["customer_rating"]]
    with np.errstate(invalid="ignore"):
        bad = col.astype(np.int64)         # BUG: NaN becomes a huge negative number, silently
    say(f"  BUG    : casting ratings with NaN to int gave min={bad.min()} (garbage instead of 'missing').")
    ok = col[~np.isnan(col)].astype(np.int64)
    say(f"  FIX    : drop/mask NaN first, then cast -> min={ok.min()} max={ok.max()}; "
        "and never replace missing ratings with 0.")
    a = np.arange(3)
    try:
        a + np.arange(4)
    except ValueError as e:
        say(f"  Shape mismatch caught: {e}")
    small = np.array([100], dtype=np.int8)
    say(f"  Overflow demo: int8 100+100 = {(small + small)[0]} (wraps!). Money arrays use float64.")
    view_ = raw[:3]
    cp = raw[:3].copy()
    say(f"  View vs copy: slice shares memory={np.shares_memory(view_, raw)}, copy shares={np.shares_memory(cp, raw)}")
    say("  axis reminder: sum(axis=0) collapses rows (one value per column); sum(axis=1) collapses columns.")
    say("  (and/or) bug: `(a>1) and (a<3)` raises ValueError for arrays; use `(a>1) & (a<3)` with parentheses.")

    # Optimisation timing
    qty, price, disc = view[:, 5], view[:, 6], view[:, 8]
    t0 = time.perf_counter()
    loop = 0.0
    for i in range(len(qty)):
        loop += qty[i] * price[i] * (1 - disc[i])
    t_loop = time.perf_counter() - t0
    t0 = time.perf_counter()
    vec = float(np.sum(qty * price * (1 - disc)))
    t_vec = time.perf_counter() - t0
    np.testing.assert_allclose(loop, vec)
    say(f"\n  Runtime: python loop {t_loop * 1e3:.2f} ms vs vectorised {t_vec * 1e3:.3f} ms "
        f"(same answer: {vec:,.2f})")
    say("ALL VALIDATION ASSERTIONS PASSED")


# ----------------------------------------------------------------------------
# CHARTS (optional)
# ----------------------------------------------------------------------------
def make_charts(groups, daily, scen, disc):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        say("\n(matplotlib not installed - charts skipped. `pip install matplotlib` to enable.)")
        return
    o_names, o_rev, o_gp, o_u = groups["outlet"]
    p_names, p_rev, p_gp, p_u, p_margin = groups["product"]

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    x = np.arange(3)
    ax[0].bar(x - 0.2, o_rev, 0.4, label="Net revenue")
    ax[0].bar(x + 0.2, o_gp, 0.4, label="Gross profit")
    ax[0].set_xticks(x, o_names)
    ax[0].set_title("Outlets: revenue vs gross profit (INR)")
    ax[0].legend()
    order = np.argsort(-p_gp)
    ax[1].barh(p_names[order][::-1], p_gp[order][::-1], color="#2a9d8f")
    ax[1].set_title("Gross profit by product (INR)")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "chart_outlet_product.png", dpi=130)
    plt.close()

    d = np.arange(1, 31)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(d, daily["rev"], marker="o", label="Daily net revenue")
    ax.plot(d, daily["ma"], lw=3, label="7-day moving average")
    f = daily["unusual"]
    ax.scatter(d[f], daily["rev"][f], s=140, facecolors="none", edgecolors="red", label="Flagged for review")
    ax.set_xlabel("day_index")
    ax.set_ylabel("INR")
    ax.set_title("Daily net revenue (30 days)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "chart_daily_trend.png", dpi=130)
    plt.close()

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for ki, kv in enumerate(scen["ks"]):
        ax.plot(scen["rates"] * 100, scen["gp"][ki], marker="o", label=f"k={kv}")
    ax.axhline(scen["base_gp"], color="grey", ls="--", label="Baseline (actual discounts)")
    ax.set_xlabel("Flat discount (%)")
    ax.set_ylabel("Gross profit (INR)")
    ax.set_title("Scenario: gross profit by discount & assumed demand response")
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "chart_scenarios.png", dpi=130)
    plt.close()
    say("\nCharts saved: chart_outlet_product.png, chart_daily_trend.png, chart_scenarios.png")


# ----------------------------------------------------------------------------
# TASK L / D8 - EXECUTIVE REPORT
# ----------------------------------------------------------------------------
def write_final_report(raw, view, masks, exclude, any_flag, mt, groups, daily, disc, anom, scen):
    o_names, o_rev, o_gp, o_u = groups["outlet"]
    p_names, p_rev, p_gp, p_u, p_margin = groups["product"]
    net, gp = mt["net_revenue"].sum(), mt["gross_profit"].sum()
    gross, dsc = mt["gross_sales"].sum(), mt["discount_amount"].sum()
    top_o, top_p_gp, top_p_u = o_names[np.argmax(o_rev)], p_names[np.argmax(p_gp)], p_names[np.argmax(p_u)]
    low_m = p_names[np.argmin(p_margin)]
    hi = masks["high_discount"].sum()
    n_dupe_ids = len(np.unique(raw[masks["duplicate_id"], 0]))

    L = []
    A = L.append
    A("# FreshFlow Juice Company - Final Analyst Report\n")
    A("## 1. Executive summary\n")
    A("**Findings**\n")
    A(f"1. **{top_o}** is the top outlet by net revenue (INR {o_rev.max():,.0f}) and by gross profit "
      f"(INR {o_gp[np.argmax(o_rev)]:,.0f}); the spread between outlets is "
      f"{(o_rev.max() - o_rev.min()) / o_rev.min() * 100:.1f}% (lowest: {o_names[np.argmin(o_rev)]}).")
    A(f"2. **{top_p_gp}** contributes the most gross profit while **{top_p_u}** sells the most units; "
      f"**{low_m}** has the lowest margin ({p_margin.min():.1f}%). Volume is not profit.")
    A(f"3. Overall gross margin is **{gp / net * 100:.1f}%** with a weighted discount of **{dsc / gross * 100:.1f}%**. "
      f"Discount vs quantity correlation is only r = {disc['r_dq']:+.2f}, while discount vs margin is "
      f"r = {disc['r_dm']:+.2f}: discounts cut margin without a visible volume gain.\n")
    A("**Recommendations**\n")
    A("1. Review the discount policy: pilot a lower, capped discount (e.g. 5-10%) at one outlet and compare "
      "volume vs a control outlet (a real test is needed - this data cannot prove cause).")
    A(f"2. Protect and promote the high-profit products ({top_p_gp}); review price/cost on {low_m}.")
    A(f"3. Fix data capture: {int(exclude.sum())} rows ({exclude.mean() * 100:.2f}%) were unusable and "
      f"{anom['n_flagged']} transactions are on the exception register; add input validation at the till.\n")

    A("## 2. Dataset profile\n")
    A(f"Source `freshflow_sales.csv`; grain = one row per transaction; {raw.shape[0]} rows x {raw.shape[1]} "
      f"columns; days 1-30; 3 outlets, 8 products. Loaded with `np.genfromtxt` (NaN for blanks).\n")
    A("## 3. Data quality\n")
    A("| Rule | Rows flagged | Disposition |\n|---|---:|---|")
    for r, m in masks.items():
        A(f"| {r} | {int(m.sum())} | {RULE_DISPOSITION[r]} |")
    A(f"\nTotal violations: {sum(int(m.sum()) for m in masks.values())}; unique flagged rows: {int(any_flag.sum())}; "
      f"excluded: {int(exclude.sum())}; retained for analysis: {len(view)}. {n_dupe_ids} IDs are shared by two "
      f"different transactions.\n")
    A("## 4. Metric definitions\n")
    A("gross = qty x price; discount = gross x rate; net = gross - discount; COGS = qty x cost; "
      "GP = net - COGS; margin % = sum(GP)/sum(net) x 100 (never the mean of row margins); "
      "avg transaction value = sum(net)/valid transactions.\n")
    A("## 5. Sales performance\n")
    A("| Outlet | Net revenue | Gross profit | Units |\n|---|---:|---:|---:|")
    for i in np.argsort(-o_rev):
        A(f"| {o_names[i]} | {o_rev[i]:,.0f} | {o_gp[i]:,.0f} | {o_u[i]:,.0f} |")
    A("\n| Product | Net revenue | Gross profit | Units | Margin % |\n|---|---:|---:|---:|---:|")
    for i in np.argsort(-p_gp):
        A(f"| {p_names[i]} | {p_rev[i]:,.0f} | {p_gp[i]:,.0f} | {p_u[i]:,.0f} | {p_margin[i]:.1f} |")
    A("\n## 6. Trend analysis\n")
    rev = daily["rev"]
    A(f"Best day {int(np.argmax(rev)) + 1} (INR {rev.max():,.0f}); worst day {int(np.argmin(rev)) + 1} "
      f"(INR {rev.min():,.0f}); days flagged: {[int(d) for d in np.nonzero(daily['unusual'])[0] + 1]}. "
      f"Only 30 days are available, so no annual seasonality is claimed. See `daily_trend.csv`.\n")
    A("## 7. Discount and profitability\n")
    A("| Band | Txns | Avg qty | Margin % |\n|---|---:|---:|---:|")
    for lab, n, aq, mg in disc["rows"]:
        A(f"| {lab} | {n} | {aq:.2f} | {mg:.1f} |")
    A("\nLimitations: observational, not randomised; product/outlet/day confounding; selection bias; "
      f"the high-discount band has only {int(hi)} transactions.\n")
    A("## 8. Anomaly register\n")
    A(f"{anom['n_flagged']} unique transactions flagged (see `exception_register.csv`). Reason-code counts: " +
      ", ".join(f"{c}={n}" for c, n in sorted(anom["counts"].items())) +
      ". Outliers were investigated, not deleted. Financial impact is shown only where price, quantity and "
      "discount are valid.\n")
    A("## 9. Scenario analysis (scenario, not forecast)\n")
    A("| Flat discount | " + " | ".join(f"k={k} GP chg%" for k in scen["ks"]) + " |")
    A("|---|" + "---:|" * len(scen["ks"]))
    for si, sr in enumerate(scen["rates"]):
        cells = [f"{(scen['gp'][ki, si] - scen['base_gp']) / scen['base_gp'] * 100:+.1f}" for ki in range(len(scen["ks"]))]
        A(f"| {sr:.0%} | " + " | ".join(cells) + " |")
    A("\nk = assumed % change in quantity per 1 percentage-point change in discount. Same records in every "
      "scenario; price and cost held constant.\n")
    A("## 10. Limitations\n")
    A("Missing price/cost rows excluded; 30-day window; gross profit excludes rent, payroll and other operating "
      "expenses; no causal inference; no inventory/waste conclusions (needs `freshflow_daily_operations.csv`).\n")
    A("## 11. Recommendations\n")
    A("| Action | Owner | Metric to monitor | Follow-up question |\n|---|---|---|---|")
    A("| Pilot capped discounts | Pricing manager | Units, GP margin by band | Does volume really change? |")
    A(f"| Focus on {top_p_gp}, fix {low_m} margin | Category manager | GP per unit | Is cost or price the issue? |")
    A("| Till-level validation + review register | Ops / IT | Rows flagged per week | Which outlet creates most errors? |")
    A("\n## 12. Appendix\n")
    A("Code: `freshflow_analysis.py`. Tests: Task K section of `quality_report.txt`. Code dictionaries: Section D1.\n")
    (OUT_DIR / "report.md").write_text("\n".join(L), encoding="utf-8")


# ----------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------
def main():
    say("FRESHFLOW JUICE COMPANY - NUMPY DATA ANALYST ASSIGNMENT")
    say(f"NumPy version: {np.__version__} | data file: {DATA_PATH}")
    print_data_dictionary()
    phase1_numpy_basics_demo()

    raw = load_raw(DATA_PATH)
    task_a_profile(raw)
    phase2_selection(raw)

    masks, expected_cat = build_quality_masks(raw)
    exclude, any_flag = task_b_c_quality(raw, masks, expected_cat)
    view, cat_clean, row_pos = build_clean_view(raw, masks, expected_cat, exclude)
    say(f"\nCleaned analytic array: {view.shape} (raw {raw.shape} preserved & read-only)")

    mt = task_d_metrics(view)
    groups = task_e_groups(view, cat_clean, mt)
    task_f_stats(view, mt)
    daily = task_g_daily(view, mt)
    disc = task_h_discounts(view, mt)
    anom = task_i_anomalies(raw, masks)
    scen = task_j_scenarios(view, mt)
    phase10_pipeline_demo(view, mt)
    task_k_validation(raw, view, mt)
    make_charts(groups, daily, scen, disc)
    write_final_report(raw, view, masks, exclude, any_flag, mt, groups, daily, disc, anom, scen)

    section("PHASE 12 - DONE")
    say(f"Files written to: {OUT_DIR}")
    (OUT_DIR / "quality_report.txt").write_text("\n".join(REPORT_LINES), encoding="utf-8")


if __name__ == "__main__":
    main()
