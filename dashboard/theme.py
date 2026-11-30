"""Visual identity: a dark 'ops room' look with Uber-style black/white and a green signal accent.

Fonts load from Google Fonts when the browser is online; the CSS falls back to system fonts otherwise.
"""
from __future__ import annotations

BG, SURFACE, SURFACE2, BORDER = "#050505", "#101113", "#17191c", "#25282d"
TEXT, MUTED = "#F4F4F5", "#8d939b"
GREEN, ORANGE, RED, BLUE, AMBER, PURPLE = "#06C167", "#FF6B35", "#FF3B5C", "#3D8BFF", "#FFB020", "#A78BFA"
SEQ = [GREEN, BLUE, ORANGE, AMBER, PURPLE, RED]

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@500;600;700&family=DM+Sans:wght@400;500;700&display=swap');
:root {{ --bg:{BG}; --surface:{SURFACE}; --surface2:{SURFACE2}; --border:{BORDER}; --text:{TEXT}; --muted:{MUTED};
        --green:{GREEN}; --orange:{ORANGE}; --red:{RED}; --blue:{BLUE}; --amber:{AMBER}; }}
html, body, [class*="css"], .stApp {{ font-family:'DM Sans', system-ui, -apple-system, 'Segoe UI', sans-serif; }}
.stApp {{ background: radial-gradient(1200px 500px at 85% -10%, rgba(6,193,103,.10), transparent 60%), var(--bg); color:var(--text); }}
[data-testid="stHeader"] {{ background: transparent; }}
#MainMenu, footer {{ visibility:hidden; }}
[data-testid="stToolbar"], .stDeployButton, [data-testid="stAppDeployButton"] {{ display:none !important; }}
.block-container {{ padding-top: 1.6rem; max-width: 1320px; }}
section[data-testid="stSidebar"] {{ background:#0a0b0c; border-right:1px solid var(--border); }}
h1,h2,h3,h4 {{ font-family:'Sora','DM Sans',sans-serif; letter-spacing:-.01em; color:var(--text); }}

/* ---------- hero ---------- */
.hero {{ display:flex; justify-content:space-between; align-items:flex-end; gap:24px; margin-bottom:.4rem; }}
.hero h1 {{ font-size:2.05rem; margin:0; line-height:1.1; }}
.hero h1 b {{ color:var(--green); font-weight:700; }}
.hero .sub {{ color:var(--muted); margin-top:.35rem; font-size:.95rem; }}
.pill {{ display:inline-flex; align-items:center; gap:6px; padding:5px 12px; border:1px solid var(--border);
        border-radius:999px; font-size:.74rem; color:var(--muted); background:var(--surface); white-space:nowrap; }}
.pill i {{ width:7px; height:7px; border-radius:50%; background:var(--amber); display:inline-block; }}
.insight {{ border:1px solid var(--border); background:linear-gradient(90deg, rgba(6,193,103,.10), rgba(6,193,103,0) 70%);
           border-left:3px solid var(--green); border-radius:10px; padding:12px 16px; margin:12px 0 18px; font-size:.98rem; }}
.insight b {{ color:var(--green); }}

/* ---------- KPI cards ---------- */
.kpi-grid {{ display:grid; grid-template-columns:repeat(3, minmax(0,1fr)); gap:14px; margin: 6px 0 10px; }}
@media (min-width: 1250px) {{ .kpi-grid {{ grid-template-columns:repeat(6, minmax(0,1fr)); }} }}
@media (max-width: 640px)  {{ .kpi-grid {{ grid-template-columns:repeat(2, minmax(0,1fr)); }} }}
.kpi {{ position:relative; overflow:hidden; background:linear-gradient(180deg, var(--surface2), var(--surface));
       border:1px solid var(--border); border-radius:16px; padding:15px 16px 12px; min-height:168px;
       transition: transform .18s ease, border-color .18s ease, box-shadow .18s ease; }}
.kpi:hover {{ transform: translateY(-3px); border-color: color-mix(in srgb, var(--accent) 55%, var(--border));
             box-shadow: 0 10px 30px -12px color-mix(in srgb, var(--accent) 45%, transparent); }}
.kpi::before {{ content:""; position:absolute; left:0; top:0; right:0; height:3px;
               background:linear-gradient(90deg, var(--accent), transparent 85%); }}
.kpi::after {{ content:""; position:absolute; right:-40px; top:-40px; width:120px; height:120px; border-radius:50%;
              background: radial-gradient(circle, color-mix(in srgb, var(--accent) 22%, transparent), transparent 70%); pointer-events:none; }}
.kpi-top {{ display:flex; justify-content:space-between; align-items:flex-start; gap:6px; }}
.kpi-label {{ font-size:.66rem; letter-spacing:.07em; text-transform:uppercase; color:var(--muted); font-weight:700; line-height:1.2; min-height:2.4em; }}
.kpi-ico {{ width:26px; height:26px; border-radius:8px; display:grid; place-items:center; font-size:.85rem;
           background:color-mix(in srgb, var(--accent) 16%, transparent); color:var(--accent); position:relative; z-index:1; }}
.kpi-value {{ font-family:'Sora',sans-serif; font-weight:700; font-size:2rem; line-height:1.15; margin-top:10px; color:var(--text);
             font-variant-numeric: tabular-nums; }}
.kpi-unit {{ font-size:1rem; color:var(--muted); margin-left:3px; font-weight:600; }}
.chip-row {{ display:flex; flex-wrap:wrap; align-items:center; gap:3px 7px; margin-top:6px; }}
.chip {{ display:inline-block; padding:2px 8px; border-radius:999px; white-space:nowrap;
        font-size:.72rem; font-weight:700; font-variant-numeric: tabular-nums; }}
.chip.good {{ color:var(--green); background:rgba(6,193,103,.13); }}
.chip.bad  {{ color:var(--red);   background:rgba(255,59,92,.13); }}
.chip.flat {{ color:var(--muted); background:rgba(141,147,155,.14); }}
.chip-sub {{ font-size:.68rem; color:var(--muted); white-space:nowrap; }}
.kpi svg {{ display:block; width:100%; height:42px; margin-top:8px; }}
.kpi-foot {{ font-size:.68rem; color:var(--muted); margin-top:4px; }}

/* ---------- generic cards ---------- */
.card {{ background:var(--surface); border:1px solid var(--border); border-radius:14px; padding:14px 16px; height:100%; }}
.card h4 {{ margin:0 0 4px; font-size:1rem; }}
.card .tag {{ font-size:.7rem; color:var(--muted); text-transform:uppercase; letter-spacing:.08em; }}
.card .stat {{ display:grid; grid-template-columns:repeat(2, minmax(0,1fr)); gap:10px 14px; margin:10px 0; }}
.card .stat div {{ font-size:.72rem; color:var(--muted); }}
.card .stat b {{ display:block; font-family:'Sora',sans-serif; font-size:1.15rem; color:var(--text); }}
.card p {{ color:var(--muted); font-size:.84rem; margin:6px 0 0; line-height:1.45; }}
.note {{ border:1px dashed var(--border); border-radius:10px; padding:10px 14px; color:var(--muted); font-size:.85rem; }}
.warn {{ border:1px solid rgba(255,176,32,.35); background:rgba(255,176,32,.07); border-radius:10px; padding:10px 14px;
        color:#f0d7a3; font-size:.85rem; }}
.section-title {{ font-family:'Sora',sans-serif; font-size:1.05rem; font-weight:600; margin:22px 0 2px; }}
.section-sub {{ color:var(--muted); font-size:.85rem; margin-bottom:8px; }}

/* ---------- tabs ---------- */
button[data-baseweb="tab"] {{ font-family:'Sora',sans-serif; font-weight:600; color:var(--muted); }}
button[data-baseweb="tab"][aria-selected="true"] {{ color:var(--text); }}
div[data-baseweb="tab-highlight"] {{ background-color:var(--green) !important; }}
div[data-testid="stMetric"] {{ background:var(--surface); border:1px solid var(--border); border-radius:12px; padding:10px 14px; }}
</style>
"""

PLOT_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="DM Sans, system-ui, sans-serif", color=TEXT, size=12),
    margin=dict(l=10, r=10, t=78, b=10),
    legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, font=dict(size=11)),
    hoverlabel=dict(bgcolor=SURFACE2, bordercolor=BORDER, font=dict(color=TEXT)),
    title=dict(font=dict(family="Sora, sans-serif", size=14), x=0.0, xanchor="left", y=0.97, yanchor="top"),
)


def style_fig(fig, title: str | None = None, height: int = 340):
    """Apply the dark theme to a Plotly figure."""
    fig.update_layout(**PLOT_LAYOUT, height=height)
    if title:
        fig.update_layout(title_text=title)
    fig.update_xaxes(gridcolor="#1c1f23", zerolinecolor="#1c1f23", linecolor=BORDER)
    fig.update_yaxes(gridcolor="#1c1f23", zerolinecolor="#1c1f23", linecolor=BORDER)
    return fig
