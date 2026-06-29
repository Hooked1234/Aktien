"""
Stock Radar – Version 1
========================
Lokales Beobachtungs-Dashboard für Felix' Watchlist.

Start:
    pip install streamlit pandas numpy yfinance plotly matplotlib
    streamlit run app.py

Umfang V1 (laut Plan):
    - Watchlist im Code (nach Einsatzgröße sortiert)
    - Kursdaten via yfinance
    - Tab 1: Übersicht mit Performance-Tabelle + Score
    - Tab 2: Einzelaktie mit Chart (Kurs, MA50, MA200) + Kennzahlen
    - Tab 3: Tagesreport (Top-Mover, Score-Ranking, Zusammenfassung)
    - Regelbasierter, transparenter Score (Momentum, Volatilität,
      52W-Abstand, 200-Tage-Trend) – KEINE Kauf-/Verkaufsempfehlung.

News-Modul und SQLite-Datenhaltung folgen laut Plan in V2/V3.

WICHTIG zu den Tickern:
    Aktien sind eindeutig. Bei ETFs/ETCs und Auslandswerten sind die
    Kürzel mit  verify=True  markiert – bitte auf justETF o. Ä. prüfen
    und ggf. korrigieren. Fehlt ein Ticker (z. B. Silver 2x), erscheint
    die Position oben in der "Bitte korrigieren"-Liste, ohne Absturz.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

# --------------------------------------------------------------------------- #
# Watchlist – sortiert nach Einsatzgröße (größte Position zuerst)
# verify=True  -> Ticker bitte prüfen (ETF/ETC oder Auslandsbörse)
# ticker=None  -> Ticker fehlt, muss noch ergänzt werden
# --------------------------------------------------------------------------- #
WATCHLIST: list[dict] = [
    {"name": "FTSE All-World High Dividend Yield (Acc)", "ticker": "VGWD.DE", "verify": True,
     "note": "Vanguard FTSE All-World HDY Acc – Xetra-Kürzel prüfen"},
    {"name": "Rheinmetall",                "ticker": "RHM.DE",  "verify": False, "note": ""},
    {"name": "Airbus",                     "ticker": "AIR.PA",  "verify": False, "note": ""},
    {"name": "Microsoft",                  "ticker": "MSFT",    "verify": False, "note": ""},
    {"name": "NVIDIA",                     "ticker": "NVDA",    "verify": False, "note": ""},
    {"name": "Amazon.com",                 "ticker": "AMZN",    "verify": False, "note": ""},
    {"name": "McDonald's",                 "ticker": "MCD",     "verify": False, "note": ""},
    {"name": "Coca-Cola",                  "ticker": "KO",      "verify": False, "note": ""},
    {"name": "Core S&P 500 (Acc)",         "ticker": "SXR8.DE", "verify": True,
     "note": "iShares Core S&P 500 Acc – alt: CSPX.L"},
    # "apple physical gold usd (acc)" -> als ZWEI Positionen interpretiert.
    # Lösch die, die du nicht gemeint hast.
    {"name": "Apple",                      "ticker": "AAPL",    "verify": False,
     "note": "Aus 'apple physical gold' herausgelöst – ggf. löschen"},
    {"name": "Physical Gold (Acc)",        "ticker": "4GLD.DE", "verify": True,
     "note": "Xetra-Gold/Physical-Gold-ETC – Kürzel prüfen, alt: SGLN.L"},
    {"name": "SAP",                        "ticker": "SAP.DE",  "verify": False, "note": ""},
    {"name": "Oracle",                     "ticker": "ORCL",    "verify": False, "note": ""},
    {"name": "Deutsche Bank",              "ticker": "DBK.DE",  "verify": False, "note": ""},
    {"name": "Deutsche Telekom",           "ticker": "DTE.DE",  "verify": False, "note": ""},
    {"name": "IonQ",                       "ticker": "IONQ",    "verify": False, "note": ""},
    {"name": "Rigetti Computing",          "ticker": "RGTI",    "verify": False, "note": ""},
    {"name": "Rocket Lab",                 "ticker": "RKLB",    "verify": False, "note": ""},
    {"name": "Heidelberg Materials",       "ticker": "HEI.DE",  "verify": False, "note": ""},
    {"name": "Bayer",                      "ticker": "BAYN.DE", "verify": False, "note": ""},
    {"name": "MongoDB (A)",                "ticker": "MDB",     "verify": False, "note": ""},
    {"name": "Meta Platforms (A)",         "ticker": "META",    "verify": False, "note": ""},
    {"name": "Red Cat Holdings",           "ticker": "RCAT",    "verify": False, "note": ""},
    {"name": "IREN",                       "ticker": "IREN",    "verify": False, "note": ""},
    {"name": "BioNTech (ADR)",             "ticker": "BNTX",    "verify": False, "note": ""},
    {"name": "Lithium Americas",           "ticker": "LAC",     "verify": False, "note": ""},
    {"name": "RTX Corporation",            "ticker": "RTX",     "verify": False, "note": ""},
    {"name": "Netflix",                    "ticker": "NFLX",    "verify": False, "note": ""},
    {"name": "Patriot Battery Metals",     "ticker": "PMET.TO", "verify": True,
     "note": "Börse prüfen – Toronto PMET.TO vs. Xetra/ASX"},
    {"name": "Mitsubishi Heavy Inds.",     "ticker": "7011.T",  "verify": True,
     "note": "Tokio – alt: ADR MHVYF"},
    {"name": "BYD",                        "ticker": "1211.HK", "verify": True,
     "note": "Hongkong 1211.HK vs. US-ADR BYDDY"},
    {"name": "DroneShield",                "ticker": "DRO.AX",  "verify": True,
     "note": "Australien (ASX) – alt: ADR DRSHF"},
    {"name": "Silver 2x Daily Leveraged",  "ticker": None,      "verify": True,
     "note": "TICKER FEHLT – z. B. WisdomTree/GraniteShares; bitte ergänzen"},
    {"name": "Physical Silver",            "ticker": "4SLV.DE", "verify": True,
     "note": "Physical-Silver-ETC – Kürzel prüfen, alt: SSLN.L"},
]

# --------------------------------------------------------------------------- #
# Datenbeschaffung
# --------------------------------------------------------------------------- #


@st.cache_data(ttl=900, show_spinner=False)
def fetch_history(ticker: str, period: str = "2y") -> pd.DataFrame:
    """Tageskurse für einen Ticker. Leeres DataFrame, wenn nichts kommt."""
    try:
        df = yf.Ticker(ticker).history(period=period, auto_adjust=True)
    except Exception:
        return pd.DataFrame()
    if df is None or df.empty or "Close" not in df:
        return pd.DataFrame()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df


def pct_change_over(close: pd.Series, days: int) -> float | None:
    """Prozentuale Veränderung über die letzten `days` Handelstage."""
    if len(close) < days + 1:
        return None
    past = close.iloc[-(days + 1)]
    last = close.iloc[-1]
    if past == 0 or pd.isna(past) or pd.isna(last):
        return None
    return (last / past - 1.0) * 100.0


def ytd_change(close: pd.Series) -> float | None:
    """Veränderung seit Jahresbeginn."""
    if close.empty:
        return None
    year_start = dt.datetime(close.index[-1].year, 1, 1, tzinfo=close.index.tz)
    ytd = close[close.index >= year_start]
    if len(ytd) < 2:
        return None
    first = ytd.iloc[0]
    if first == 0 or pd.isna(first):
        return None
    return (close.iloc[-1] / first - 1.0) * 100.0


# --------------------------------------------------------------------------- #
# Regelbasierter Score (transparent, anpassbar)
# --------------------------------------------------------------------------- #


def score(close: pd.Series) -> tuple[float | None, dict]:
    """
    Liefert (Gesamtscore 0–100, Detail-Komponenten).

    Vier gleichgewichtete Bausteine. Gewichte unten frei anpassbar.
    Das ist eine Beobachtungshilfe, KEINE Empfehlung.
    """
    if len(close) < 60:
        return None, {}

    last = close.iloc[-1]

    # 1) Momentum: 3-Monats-Performance, auf 0–100 gemappt (-20 % .. +20 %)
    mom = pct_change_over(close, 63)
    mom_score = None if mom is None else float(np.clip((mom + 20) / 40 * 100, 0, 100))

    # 2) Volatilität: ann. Tagesvola, niedrig = besser (10 % .. 60 %)
    rets = close.pct_change().dropna()
    if len(rets) >= 21:
        vol = rets.iloc[-63:].std() * np.sqrt(252) * 100
        vol_score = float(np.clip((60 - vol) / 50 * 100, 0, 100))
    else:
        vol, vol_score = None, None

    # 3) Abstand zum 52-Wochen-Hoch: nahe am Hoch = stark (-40 % .. 0 %)
    window = close.iloc[-252:] if len(close) >= 252 else close
    high_52w = window.max()
    dist_high = (last / high_52w - 1.0) * 100 if high_52w else None
    high_score = None if dist_high is None else float(np.clip((dist_high + 40) / 40 * 100, 0, 100))

    # 4) 200-Tage-Trend: Kurs über/unter MA200 (-15 % .. +15 %)
    if len(close) >= 200:
        ma200 = close.rolling(200).mean().iloc[-1]
        trend = (last / ma200 - 1.0) * 100 if ma200 else None
        trend_score = None if trend is None else float(np.clip((trend + 15) / 30 * 100, 0, 100))
    else:
        trend, trend_score = None, None

    # ---- Gewichte (Summe = 1.0) – hier justieren, wenn du andere Schwerpunkte willst
    weights = {"momentum": 0.30, "volatilität": 0.20, "52w_hoch": 0.25, "trend200": 0.25}
    parts = {
        "momentum": mom_score,
        "volatilität": vol_score,
        "52w_hoch": high_score,
        "trend200": trend_score,
    }

    valid = {k: v for k, v in parts.items() if v is not None}
    if not valid:
        return None, {}
    wsum = sum(weights[k] for k in valid)
    total = sum(weights[k] * v for k, v in valid.items()) / wsum

    detail = {
        "momentum_3m_%": mom,
        "vola_ann_%": vol,
        "abstand_52w_hoch_%": dist_high,
        "abstand_ma200_%": trend,
    }
    return round(total, 1), detail


# --------------------------------------------------------------------------- #
# Aggregation über die ganze Watchlist
# --------------------------------------------------------------------------- #


@st.cache_data(ttl=900, show_spinner=True)
def build_overview() -> tuple[pd.DataFrame, list[dict]]:
    """Baut die Performance-/Score-Tabelle und sammelt Problemfälle."""
    rows, problems = [], []

    for pos in WATCHLIST:
        name, ticker = pos["name"], pos["ticker"]

        if not ticker:
            problems.append({**pos, "grund": "Kein Ticker hinterlegt"})
            continue

        hist = fetch_history(ticker)
        if hist.empty:
            problems.append({**pos, "grund": "Keine Daten von yfinance"})
            continue

        close = hist["Close"].dropna()
        sc, _ = score(close)

        rows.append({
            "Position": name,
            "Ticker": ticker,
            "Kurs": round(float(close.iloc[-1]), 2),
            "1T %": pct_change_over(close, 1),
            "1W %": pct_change_over(close, 5),
            "1M %": pct_change_over(close, 21),
            "YTD %": ytd_change(close),
            "1J %": pct_change_over(close, 252),
            "Score": sc,
            "Prüfen": "⚠️" if pos["verify"] else "",
        })

    df = pd.DataFrame(rows)
    return df, problems


def style_overview(df: pd.DataFrame):
    pct_cols = [c for c in df.columns if c.endswith("%")]
    fmt = {c: "{:+.2f}" for c in pct_cols}
    fmt["Kurs"] = "{:.2f}"
    fmt["Score"] = "{:.1f}"
    return (
        df.style
        .format(fmt, na_rep="–")
        .background_gradient(cmap="RdYlGn", subset=pct_cols, vmin=-10, vmax=10)
        .background_gradient(cmap="RdYlGn", subset=["Score"], vmin=0, vmax=100)
    )


# --------------------------------------------------------------------------- #
# UI
# --------------------------------------------------------------------------- #

st.set_page_config(page_title="Stock Radar", page_icon="📈", layout="wide")
st.title("📈 Stock Radar")
st.caption("Version 1 · regelbasierte Beobachtungshilfe – keine Kauf-/Verkaufsempfehlung")

overview, problems = build_overview()

if problems:
    with st.expander(f"⚠️ Bitte korrigieren ({len(problems)} Positionen ohne Daten)", expanded=True):
        st.dataframe(
            pd.DataFrame(problems)[["name", "ticker", "grund", "note"]]
            .rename(columns={"name": "Position", "ticker": "Ticker",
                             "grund": "Grund", "note": "Hinweis"}),
            hide_index=True, use_container_width=True,
        )

tab_ueber, tab_einzel, tab_report = st.tabs(["📊 Übersicht", "🔍 Einzelaktie", "📰 Tagesreport"])

# ---- Tab 1: Übersicht ----------------------------------------------------- #
with tab_ueber:
    st.subheader("Performance & Score")
    if overview.empty:
        st.info("Noch keine Daten – bitte Ticker oben korrigieren.")
    else:
        st.dataframe(style_overview(overview), hide_index=True, use_container_width=True,
                     height=min(70 + 35 * len(overview), 1200))
        st.caption("Spalten 1T–1J: prozentuale Kursveränderung. ⚠️ = Ticker prüfen.")

# ---- Tab 2: Einzelaktie --------------------------------------------------- #
with tab_einzel:
    valid_names = [p["name"] for p in WATCHLIST if p["ticker"]]
    if not valid_names:
        st.info("Keine gültigen Ticker vorhanden.")
    else:
        choice = st.selectbox("Position auswählen", valid_names)
        pos = next(p for p in WATCHLIST if p["name"] == choice)
        hist = fetch_history(pos["ticker"])

        if hist.empty:
            st.warning(f"Keine Daten für {pos['ticker']}.")
        else:
            close = hist["Close"].dropna()
            ma50 = close.rolling(50).mean()
            ma200 = close.rolling(200).mean()
            sc, detail = score(close)

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Kurs", f"{close.iloc[-1]:,.2f}")
            d1 = pct_change_over(close, 1)
            c2.metric("1 Tag", "–" if d1 is None else f"{d1:+.2f} %")
            ytd = ytd_change(close)
            c3.metric("YTD", "–" if ytd is None else f"{ytd:+.2f} %")
            c4.metric("Score", "–" if sc is None else f"{sc:.1f}")

            fig = go.Figure()
            fig.add_trace(go.Scatter(x=close.index, y=close, name="Kurs", line=dict(width=1.6)))
            fig.add_trace(go.Scatter(x=ma50.index, y=ma50, name="MA50",
                                     line=dict(width=1, dash="dot")))
            fig.add_trace(go.Scatter(x=ma200.index, y=ma200, name="MA200",
                                     line=dict(width=1, dash="dash")))
            fig.update_layout(height=480, margin=dict(l=0, r=0, t=30, b=0),
                              legend=dict(orientation="h", y=1.05),
                              hovermode="x unified")
            st.plotly_chart(fig, use_container_width=True)

            if detail:
                st.subheader("Score-Komponenten")
                st.dataframe(
                    pd.DataFrame([
                        {"Kennzahl": "Momentum (3M)", "Wert %": detail["momentum_3m_%"]},
                        {"Kennzahl": "Volatilität (annual.)", "Wert %": detail["vola_ann_%"]},
                        {"Kennzahl": "Abstand 52W-Hoch", "Wert %": detail["abstand_52w_hoch_%"]},
                        {"Kennzahl": "Abstand MA200", "Wert %": detail["abstand_ma200_%"]},
                    ]).style.format({"Wert %": "{:+.2f}"}, na_rep="–"),
                    hide_index=True, use_container_width=True,
                )
            if pos["note"]:
                st.caption(f"Hinweis: {pos['note']}")

# ---- Tab 3: Tagesreport --------------------------------------------------- #
with tab_report:
    st.subheader(f"Tagesreport · {dt.date.today():%d.%m.%Y}")
    if overview.empty:
        st.info("Noch keine Daten.")
    else:
        movers = overview.dropna(subset=["1T %"]).sort_values("1T %", ascending=False)
        col_up, col_down = st.columns(2)
        with col_up:
            st.markdown("**🟢 Top-Gewinner (1 Tag)**")
            st.dataframe(movers.head(5)[["Position", "1T %"]]
                         .style.format({"1T %": "{:+.2f}"}),
                         hide_index=True, use_container_width=True)
        with col_down:
            st.markdown("**🔴 Top-Verlierer (1 Tag)**")
            st.dataframe(movers.tail(5).iloc[::-1][["Position", "1T %"]]
                         .style.format({"1T %": "{:+.2f}"}),
                         hide_index=True, use_container_width=True)

        st.markdown("**🏅 Score-Ranking**")
        ranked = overview.dropna(subset=["Score"]).sort_values("Score", ascending=False)
        st.dataframe(ranked[["Position", "Score", "1M %", "YTD %"]]
                     .style.format({"Score": "{:.1f}", "1M %": "{:+.2f}", "YTD %": "{:+.2f}"},
                                   na_rep="–")
                     .background_gradient(cmap="RdYlGn", subset=["Score"], vmin=0, vmax=100),
                     hide_index=True, use_container_width=True)

        if not movers.empty:
            best, worst = movers.iloc[0], movers.iloc[-1]
            st.markdown(
                f"**Zusammenfassung:** Stärkste Position heute "
                f"*{best['Position']}* ({best['1T %']:+.2f} %), schwächste "
                f"*{worst['Position']}* ({worst['1T %']:+.2f} %). "
                f"{len(overview)} Positionen mit Daten, {len(problems)} zu prüfen."
            )

st.caption("Daten via yfinance · Cache 15 Min · Score = Momentum/Vola/52W-Hoch/MA200, gleichgewichtet anpassbar.")
