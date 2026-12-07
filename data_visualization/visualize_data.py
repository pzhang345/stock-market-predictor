import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 18})  # large enough to read when placed on the poster
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from loadDataset import load_test, load_train

TRAIN_C = "#257de0"
TEST_C = "#f47230"
DARK = "#191919"
MID = "#666666"
GRID = "#e0e0e0"
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
SECTOR_CACHE = os.path.join(ROOT, "data", "sectors.json")
DPI = 150


def style_axes(ax, grid_axis="both"):
    """Recessive axes: no top/right spines, light grid behind data, dark gray text."""
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MID)
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MID)
    ax.xaxis.label.set_color(MID)
    ax.yaxis.label.set_color(MID)
    ax.title.set_color(DARK)


def legend(ax, handles, loc="best"):
    leg = ax.legend(handles=handles, loc=loc, frameon=False, fontsize=15)
    for t in leg.get_texts():
        t.set_color(DARK)
    return leg


def save(fig, name):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


def load_aligned(loader):
    """Return (tickers, prices[n_tickers, T]) aligned to the shortest length, from the end."""
    data = loader()
    tickers = sorted(data)
    T = min(len(data[t]) for t in tickers)
    prices = np.vstack([np.asarray(data[t], dtype=float)[-T:] for t in tickers])
    return tickers, prices


def fig_return_histogram(splits, cap=1000.0):
    """Total-return histogram; values >= cap are folded into the last (overflow) bin."""
    lo = -100.0
    bins = np.linspace(lo, cap + 50, 24)  # 50-point bins; last bin [cap, cap+50) = overflow
    fig, ax = plt.subplots(figsize=(7, 6))
    res, handles, n_over = {}, [], {}
    for name, d in splits.items():
        p = d["prices"]
        tot = (p[:, -1] / p[:, 0] - 1) * 100
        n_over[name] = int((tot >= cap).sum())
        clipped = np.minimum(tot, cap + 25)  # >= cap lands only in the overflow bin
        w = np.full(tot.size, 100.0 / tot.size)
        ax.hist(clipped, bins=bins, weights=w, histtype="step", lw=2, color=d["color"])
        res[name] = dict(median=float(np.median(tot)), max=float(tot.max()), over=n_over[name])
        handles.append(Line2D([0], [0], color=d["color"], lw=2,
                              label="%s, median %+.0f%%" % (d["label"], res[name]["median"])))
    ax.axvline(0, color="#b0b0b0", lw=1, zorder=1)
    ticks = [0, 200, 400, 600, 800, cap + 25]
    ax.set_xticks(ticks)
    ax.set_xticklabels(["%d%%" % t for t in ticks[:-1]] + ["1000%+"])
    ax.set_xlim(lo, cap + 50)
    ax.set_xlabel("Total return over ~10 years")
    ax.set_ylabel("% of tickers")
    ax.set_title("Total return per ticker", loc="left")
    style_axes(ax)
    legend(ax, handles, loc="upper right")
    ax.text(0.99, 0.80, "Tickers at 1000%+: " + ", ".join(
            "%s %d" % (splits[n]["short"].lower(), n_over[n]) for n in splits),
            transform=ax.transAxes, ha="right", va="top", fontsize=14, color=MID)
    save(fig, "return_histogram.png")
    return res


def _lookup_sector(t):
    import yfinance as yf
    try:
        return t, (yf.Ticker(t).info.get("sector") or "Unknown")
    except Exception:
        return t, "Unknown"


def get_sectors(tickers):
    """Return {ticker: sector}, using data/sectors.json when present."""
    cache = {}
    if os.path.exists(SECTOR_CACHE):
        with open(SECTOR_CACHE) as f:
            cache = json.load(f)
    todo = [t for t in tickers if t not in cache]
    if todo:
        print("looking up sectors for %d tickers via yfinance..." % len(todo))
        with ThreadPoolExecutor(max_workers=8) as ex:
            for t, s in ex.map(_lookup_sector, todo):
                cache[t] = s
        os.makedirs(os.path.dirname(SECTOR_CACHE), exist_ok=True)
        with open(SECTOR_CACHE, "w") as f:
            json.dump(cache, f, indent=1, sort_keys=True)
    return {t: cache[t] for t in tickers}


def fig_sector_bars(splits):
    sec = get_sectors(sorted({t for d in splits.values() for t in d["tickers"]}))
    unknown = sum(1 for s in sec.values() if s == "Unknown")
    print("sector lookups: %d ok, %d Unknown (of %d)" % (len(sec) - unknown, unknown, len(sec)))
    if unknown == len(sec):
        print("SKIPPED sector_bars.png: all sector lookups failed (no network / rate limited?)")
        if os.path.exists(SECTOR_CACHE):
            os.remove(SECTOR_CACHE)  # do not cache a total failure
        return None
    shares = {}
    for name, d in splits.items():
        vals = [sec[t] for t in d["tickers"]]
        shares[name] = {s: 100.0 * vals.count(s) / len(vals) for s in set(sec.values())}
    names = sorted(shares["train"], key=lambda s: (shares["train"][s], shares["test"][s]))
    y = np.arange(len(names))
    h = 0.38
    gap = 0.04  # extra separation between paired bars (axis units)
    fig, ax = plt.subplots(figsize=(7, 6))
    xmax = max(max(v.values()) for v in shares.values())
    for name, off in (("train", +(h + gap) / 2), ("test", -(h + gap) / 2)):
        d = splits[name]
        v = np.array([shares[name][s] for s in names])
        ax.barh(y + off, v, height=h, color=d["color"])
        for yy, vv in zip(y + off, v):
            ax.text(vv + xmax * 0.01, yy, "%.1f%%" % vv, va="center", fontsize=13, color=DARK)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlim(0, xmax * 1.12)
    ax.set_xlabel("% of tickers in the split")
    ax.set_title("Share of tickers by sector", loc="left")
    style_axes(ax, grid_axis="x")
    ax.grid(False, axis="y")
    legend(ax, [Patch(color=d["color"], label=d["label"]) for d in splits.values()],
           loc="lower right")
    save(fig, "sector_bars.png")
    return shares, unknown


def main():
    splits = {}
    for key, loader, short in (("train", load_train, "Train"), ("test", load_test, "Test")):
        tickers, prices = load_aligned(loader)
        print("%s: tickers=%d length=%d" % (key, *prices.shape))
        splits[key] = dict(
            tickers=tickers, prices=prices, short=short,
            color=TRAIN_C if key == "train" else TEST_C,
            label="%s (%d tickers)" % (short, len(tickers)),
        )
    print("total return summary:", fig_return_histogram(splits))
    try:
        out = fig_sector_bars(splits)
        if out:
            for n, s in out[0].items():
                print(n, {k: round(v, 1) for k, v in sorted(s.items(), key=lambda kv: -kv[1])})
    except Exception as e:  # keep the other figure usable if sector lookup breaks
        print("SKIPPED sector_bars.png: %r" % e)


if __name__ == "__main__":
    main()
