"""目標價工具的兩張互動圖（Plotly：可以放大、拖曳、滑鼠移上去看細節）。

1. price_with_targets：股價、每則新聞的目標價、碰到目標價的那一天
2. compare_growth：同一天買進，每樣東西 1 元變成多少，加上目標價的位置

Colab 和 Gradio 網頁都能直接顯示（Gradio 用 gr.Plot）。Plotly 在瀏覽器裡畫，中文字不會變方塊。
數字都來自 target_price.py，這裡只負責畫。

目錄
1. 顏色（每家券商、每個比較對象固定一個顏色）
2. 走勢圖：股價、新聞、目標價
3. 比較圖：同一天買別的東西
"""
import pandas as pd

from . import settings
from .target_price import BROKER_ALIASES, stock_label

# ---------------------------------------------------------------
# 1. 顏色
# ---------------------------------------------------------------
# 兩套顏色：黑底（網頁預設，跟網頁一樣的老錢風底色和象牙白字）和白底（印報告用），由 settings.CHART_STYLE 決定
# 每套 8 個色盲也分得出來的顏色，順序固定（用 dataviz 的檢查程式驗過：亮度、彩度、相鄰兩色差距、和底色的對比）
STYLES = {
    "dark": {
        "palette": ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"],
        "paper": "#141716", "plot": "#141716", "price": "#e2dccd", "grid": "#242723", "axis": "#4a4232",
        "text": "#ece4d3", "muted": "#a59c8a", "other": "#7d776a", "edge": "#141716", "hover": "#1b1f1d",
    },
    "light": {
        "palette": ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
        "paper": "#ffffff", "plot": "#ffffff", "price": "#3d3d3d", "grid": "#e6e6e6", "axis": "#bdbdbd",
        "text": "#191919", "muted": "#666666", "other": "#8c8c8c", "edge": "#ffffff", "hover": "#ffffff",
    },
}
STYLE = STYLES.get(getattr(settings, "CHART_STYLE", "dark"), STYLES["dark"])
PALETTE = STYLE["palette"]
OTHER_COLOR = STYLE["other"]    # 第 9 個以後一律灰色
PRICE_COLOR = STYLE["price"]    # 股價線
GRID_COLOR = STYLE["grid"]
AXIS_COLOR = STYLE["axis"]
TEXT_COLOR = STYLE["text"]
MUTED_COLOR = STYLE["muted"]
EDGE_COLOR = STYLE["edge"]      # 點的外框，用底色，點和點疊在一起時分得開

# 券商的顏色跟著券商走，不跟著順序走：篩掉幾家，剩下的顏色也不會變
BROKER_COLORS = dict(zip(BROKER_ALIASES, PALETTE))

# 比較對象的顏色也固定：股票本身是藍色，0050 橘色，黃金黃色……
ASSET_COLORS = {settings.BENCHMARK: PALETTE[1], "黃金": PALETTE[3], "白銀": PALETTE[6], "原油": PALETTE[7]}
EXTRA_COLORS = [PALETTE[2], PALETTE[4], PALETTE[5]]


def broker_color(broker, extra=None):
    """主要五家固定顏色；其他券商依出現順序用剩下的顏色，用完就灰色。"""
    if broker in BROKER_COLORS:
        return BROKER_COLORS[broker]
    extra = extra if extra is not None else {}
    if broker not in extra:
        spare = PALETTE[len(BROKER_COLORS):]
        extra[broker] = spare[len(extra)] if len(extra) < len(spare) else OTHER_COLOR
    return extra[broker]


def _layout(fig, title, y_title):
    fig.update_layout(
        title={"text": title, "x": 0.01, "xanchor": "left", "y": 0.975, "yref": "container", "yanchor": "top",
               "font": {"size": 17, "color": TEXT_COLOR}},
        template="plotly_dark" if STYLE is STYLES["dark"] else "plotly_white",
        paper_bgcolor=STYLE["paper"], plot_bgcolor=STYLE["plot"],
        height=560, margin={"l": 60, "r": 110, "t": 115, "b": 50},
        hovermode="closest", font={"family": "Noto Sans TC, PingFang TC, Microsoft JhengHei, sans-serif",
                                   "color": TEXT_COLOR, "size": 13},
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0, "font": {"size": 12},
                "bgcolor": "rgba(0,0,0,0)"},
        hoverlabel={"bgcolor": STYLE["hover"], "bordercolor": AXIS_COLOR, "font": {"color": TEXT_COLOR}},
    )
    fig.update_xaxes(showgrid=False, linecolor=AXIS_COLOR, ticks="outside", tickcolor=AXIS_COLOR)
    fig.update_yaxes(title=y_title, gridcolor=GRID_COLOR, zeroline=False, tickformat=",", linecolor=AXIS_COLOR)
    return fig


def _short(text, limit=40):
    text = str(text or "")
    return text if len(text) <= limit else text[:limit] + "…"


def _number(value):
    return "" if value is None or pd.isna(value) else f"{value:,.0f}"


# ---------------------------------------------------------------
# 2. 走勢圖：股價、新聞、目標價
# ---------------------------------------------------------------
def price_with_targets(outcomes, prices, ticker, title=None):
    """股價線＋每則新聞的目標價。

    outcomes：target_price.news_outcomes() 的表（可以先用篩選器篩過）。
    每則新聞在新聞日畫一個點，高度是目標價，往右畫一條水平短線（一年，或到今天）。
    碰到目標價的那一天，在股價線上畫一顆星。
    """
    import plotly.graph_objects as go

    ticker = str(ticker)
    table = prices[ticker]
    rows = outcomes[outcomes["股票"] == ticker] if len(outcomes) else outcomes
    start = pd.Timestamp(rows["新聞日期"].min()) - pd.Timedelta(days=60) if len(rows) else table.index[0]
    shown = table.loc[start:]
    now_day = shown.index[-1]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=shown.index, y=shown["close"], mode="lines", name=f"{stock_label(ticker)} 收盤價（沒有還原）",
        line={"color": PRICE_COLOR, "width": 1.6},
        hovertemplate="%{x|%Y-%m-%d}<br>收盤 %{y:,.1f}<extra></extra>",
    ))

    extra = {}
    for broker, group in rows.groupby("券商", sort=False):
        color = broker_color(broker, extra)
        days = pd.to_datetime(group["新聞日期"])
        # 目標價短線：新聞日到一年後（還沒滿一年就到今天）；None 讓每一段分開
        xs, ys = [], []
        for day, target in zip(days, group["目標價"]):
            end = min(day + pd.Timedelta(days=settings.HIT_WINDOW_DAYS), now_day)
            xs += [day, end, None]
            ys += [target, target, None]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line={"color": color, "width": 2},
                                 opacity=0.55, legendgroup=broker, showlegend=False, hoverinfo="skip"))
        hover = [
            f"<b>{broker}</b>　{day:%Y-%m-%d}<br>評等：{rating}<br>目標價：{_number(target)}"
            + (f"（前次 {_number(previous)}）" if pd.notna(previous) else "")
            + f"<br>新聞當天收盤：{_number(base)}"
            + (f"<br>碰到目標價：{hit}（{days_taken:.0f} 天）" if pd.notna(days_taken) else "<br>碰到目標價：還沒")
            + (f"<br>{_short(headline)}" if headline else "")
            for day, rating, target, previous, base, hit, days_taken, headline in zip(
                days, group["評等"], group["目標價"], group["前次目標價"], group["新聞當天收盤"],
                group["碰到日期"], group["花幾天"], group["標題"])
        ]
        fig.add_trace(go.Scatter(
            x=days, y=group["目標價"], mode="markers", name=broker, legendgroup=broker,
            marker={"color": color, "size": 10, "symbol": "diamond", "line": {"color": EDGE_COLOR, "width": 2}},
            hovertext=hover, hovertemplate="%{hovertext}<extra></extra>",
        ))
        hits = group.dropna(subset=["碰到日期"])
        if len(hits):
            hit_days = pd.to_datetime(hits["碰到日期"])
            fig.add_trace(go.Scatter(
                x=hit_days, y=[table["close"].get(d) for d in hit_days], mode="markers",
                legendgroup=broker, showlegend=False,
                marker={"color": color, "size": 13, "symbol": "star", "line": {"color": EDGE_COLOR, "width": 1.5}},
                hovertext=[f"<b>{broker}</b> 的目標價 {_number(t)}<br>{d:%Y-%m-%d} 收盤碰到（新聞後 {n:.0f} 天）"
                           for t, d, n in zip(hits["目標價"], hit_days, hits["花幾天"])],
                hovertemplate="%{hovertext}<extra></extra>",
            ))
    # 圖例裡說明符號（灰色的假點，不畫在圖上）
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="◆ 新聞日的目標價　★ 碰到目標價那天",
                             marker={"color": "rgba(0,0,0,0)", "size": 1}, hoverinfo="skip"))
    title = title or f"{stock_label(ticker)}：股價和券商目標價（{len(rows)} 則有目標價的新聞，股價到 {now_day:%Y-%m-%d}）"
    return _layout(fig, title, "股價（元）")


# ---------------------------------------------------------------
# 3. 比較圖：同一天買別的東西
# ---------------------------------------------------------------
def compare_growth(growth, ticker, target=None, title=None, note=None):
    """growth：target_price.growth_from() 的表，第一欄是股票本身。

    每條線是「同一天開盤買 1 元，之後變成多少」（還原價，股息有算進去，沒扣成本）。
    target：目標價 ÷ 進場價，畫成水平虛線，看股票離它多遠。
    """
    import plotly.graph_objects as go

    ticker = str(ticker)
    fig = go.Figure()
    fig.add_hline(y=1, line={"color": AXIS_COLOR, "width": 1})
    extra_index = 0
    ends = {}
    for name in growth.columns:
        if name == ticker:
            color, width = PALETTE[0], 2.6
        elif name in ASSET_COLORS:
            color, width = ASSET_COLORS[name], 1.8
        else:
            color = EXTRA_COLORS[extra_index] if extra_index < len(EXTRA_COLORS) else OTHER_COLOR
            extra_index, width = extra_index + 1, 1.8
        series = growth[name].dropna()
        if series.empty:
            continue
        label = stock_label(name)
        fig.add_trace(go.Scatter(
            x=series.index, y=series, mode="lines", name=label, line={"color": color, "width": width},
            hovertemplate=f"{label}<br>%{{x|%Y-%m-%d}}<br>1 元 → %{{y:.2f}} 元<extra></extra>",
        ))
        ends[label] = (series.index[-1], series.iloc[-1])
    # 線的尾巴直接寫名字和最後的值，不用一直看圖例；太靠近的往上下推開，字才不會疊在一起
    if ends:
        # 先估「1 單位的值大約幾個像素」，再讓每個名字和下面那個至少差 16 像素
        all_values = growth.stack().dropna()
        low, high = min(all_values.min(), 1.0), max(all_values.max(), 1.0)
        if target is not None and pd.notna(target):
            low, high = min(low, target), max(high, target)
        pixels_per_unit = 360 / max(high - low, 0.01)
        last_pixel = None
        for label, (day, value) in sorted(ends.items(), key=lambda item: item[1][1]):
            pixel = value * pixels_per_unit
            if last_pixel is not None and pixel < last_pixel + 16:
                pixel = last_pixel + 16
            last_pixel = pixel
            fig.add_annotation(x=day, y=value, text=f"{label} {value:.2f}", showarrow=False, xanchor="left",
                               xshift=6, yshift=pixel - value * pixels_per_unit,
                               font={"size": 12, "color": TEXT_COLOR})
    if target is not None and pd.notna(target):
        fig.add_hline(y=target, line={"color": PALETTE[0], "width": 1.5, "dash": "dash"},
                      annotation_text=f"目標價的位置 {target:.2f}", annotation_position="top left",
                      annotation_font={"size": 12, "color": MUTED_COLOR})
    entry = growth.index[0] if len(growth) else None
    title = title or (f"同一天買進，1 元變成多少（{entry:%Y-%m-%d} 開盤買）" if entry is not None else "同一天買進，1 元變成多少")
    fig = _layout(fig, title, "1 元變成多少")
    fig.update_yaxes(tickformat=".2f")
    fig.update_layout(hovermode="x unified")
    if note:
        fig.add_annotation(text=note, xref="paper", yref="paper", x=0, y=-0.2, showarrow=False,
                           xanchor="left", yanchor="top", font={"size": 11, "color": MUTED_COLOR})
        fig.update_layout(margin={"b": 105})
    return fig


GROWTH_NOTE = "還原價（股息有算進去），沒扣手續費和稅。虛線＝目標價 ÷ 進場價；股票線含股息，所以可能比股價早一點碰到虛線。"
