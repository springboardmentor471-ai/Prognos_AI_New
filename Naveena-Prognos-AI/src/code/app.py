import os, pickle
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import torch, torch.nn as nn
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

st.set_page_config(page_title="PrognosAI", page_icon="⚙️",
                   layout="wide", initial_sidebar_state="expanded")

# ── NASA SVG ──────────────────────────────────────────────────────────────────
NASA_SVG = """<img src="https://i.pinimg.com/1200x/59/24/f3/5924f3af90a706d0f274671db89af7ca.jpg" style="width:56px;height:56px;border-radius:50%;object-fit:cover;border:2px solid rgba(255,255,255,0.3);box-shadow:0 0 12px rgba(37,99,235,0.4)"/>"""

# ── CLEAN PROFESSIONAL CSS ────────────────────────────────────────────────────
st.markdown("""
<style>

/* ── Dropdown menu background ── */
div[data-baseweb="popover"] {
    background-color: #1e293b !important;
}

/* ── Dropdown options ── */
div[data-baseweb="option"] {
    background-color: #1e293b !important;
    color: #ffffff !important;
}

/* ── Hover + selected in dropdown ── */
div[data-baseweb="option"]:hover,
div[data-baseweb="option"][aria-selected="true"] {
    background-color: #334155 !important;
    color: #ffffff !important;
}

/* ── Force dropdown text white ── */
div[data-baseweb="popover"] * {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}

/* 🔥 ONLY selected value (NOT label) */
div[data-baseweb="select"] span {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}

/* 🔥 THIS is the real fix */
div[data-baseweb="select"] input {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}

/* Optional: make placeholder ("Choose engine") dark */
div[data-baseweb="select"] input::placeholder {
    color: #9ca3af !important;
}
/* ── Base ── */
html,body,.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"]{
    background:#f0f4f8 !important; color:#1a202c !important;
    font-family:'Segoe UI',system-ui,sans-serif !important; font-size:15px;
}
[data-testid="stSidebar"]{
    background:#1e293b !important;
    border-right:none !important;
}
[data-testid="stSidebar"] *{ color:#94a3b8 !important; font-size:14px !important; }
[data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3{ color:#f1f5f9 !important; font-size:13px !important; }
[data-testid="stSidebar"] label{ color:#cbd5e1 !important; font-size:13px !important; }
[data-testid="stSidebar"] .stSelectbox > div > div{
    background:#334155 !important; border:1px solid #475569 !important;
    color:#f1f5f9 !important;
}

#MainMenu,footer,header{visibility:hidden !important;}
.block-container{padding-top:0 !important; max-width:1300px !important;}
p,span,div,li{font-size:15px !important; color:#1a202c !important;}
h1,h2,h3{color:#0f172a !important; font-weight:700 !important;}

/* ── TOP HEADER BAR ── */
.top-bar{
    background:linear-gradient(135deg,#0f172a 0%,#1e3a5f 60%,#0f172a 100%);
    padding:20px 32px; margin:-1rem -1rem 24px -1rem;
    display:flex; align-items:center; gap:18px;
    border-bottom:3px solid #2563eb;
}
.top-bar-title{
    font-size:26px !important; font-weight:800 !important;
    color:#ffffff !important; letter-spacing:2px; margin:0;
}
.top-bar-sub{
    font-size:13px !important; color:#94a3b8 !important;
    margin-top:3px; letter-spacing:1px;
}
.top-pill{
    display:inline-flex; align-items:center; gap:6px;
    background:rgba(255,255,255,0.08); border:1px solid rgba(255,255,255,0.15);
    border-radius:20px; padding:4px 12px;
    font-size:12px !important; color:#93c5fd !important; margin-right:6px;
}
.live-dot{
    width:7px; height:7px; border-radius:50%;
    background:#22c55e; box-shadow:0 0 6px #22c55e;
    animation:pulse 1.5s infinite;
}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:0.4}}

/* ── METRIC CARDS ── */
.card{
    background:#ffffff; border-radius:12px;
    padding:20px 18px; margin-bottom:12px;
    box-shadow:0 1px 4px rgba(0,0,0,0.08);
    border:1px solid #e2e8f0; position:relative;
    overflow:hidden;
}
.card::before{
    content:''; position:absolute;
    top:0; left:0; right:0; height:4px;
    background:var(--accent,#2563eb);
}
.card-lbl{font-size:11px !important; color:#64748b !important;
          text-transform:uppercase; letter-spacing:1.5px; font-weight:600;}
.card-val{font-size:28px !important; font-weight:800 !important;
          color:var(--accent,#1e40af) !important; line-height:1.2; margin:4px 0;}
.card-sub{font-size:12px !important; color:#94a3b8 !important;}

/* ── ALERT BANNERS ── */
.alert-box{
    border-radius:10px; padding:16px 20px; margin:12px 0;
    font-size:15px !important; font-weight:600 !important;
    display:flex; align-items:center; gap:12px;
}
.alert-icon{font-size:22px;}
.alert-normal  {background:#f0fdf4; border:1.5px solid #86efac; color:#15803d !important;}
.alert-warning {background:#fffbeb; border:1.5px solid #fcd34d; color:#92400e !important;}
.alert-critical{background:#fff1f2; border:1.5px solid #fca5a5; color:#b91c1c !important;}
.alert-failure {background:#fff1f2; border:1.5px solid #ef4444; color:#991b1b !important;
                animation:flash 1.2s ease-in-out infinite;}
@keyframes flash{0%,100%{opacity:1}50%{opacity:0.6}}

/* ── SECTION TITLES ── */
.sec-title{
    font-size:17px !important; font-weight:700 !important;
    color:#0f172a !important; padding:8px 0 10px;
    border-bottom:2px solid #e2e8f0; margin-bottom:16px;
    display:flex; align-items:center; gap:8px;
}
.sec-line{
    height:3px; width:40px; background:#2563eb;
    border-radius:2px; margin-bottom:16px;
}

/* ── FLEET TABLE ── */
.ftbl{width:100%;border-collapse:collapse;font-size:14px !important;}
.ftbl th{background:#f8fafc;color:#475569 !important;font-size:12px !important;
          font-weight:700;letter-spacing:1px;text-transform:uppercase;
          padding:11px 14px;border-bottom:2px solid #e2e8f0;text-align:left;}
.ftbl td{padding:10px 14px;border-bottom:1px solid #f1f5f9;
          color:#1e293b !important;font-size:14px !important;}
.ftbl tr:hover td{background:#f8fafc;}
.badge{display:inline-block;padding:3px 10px;border-radius:20px;
        font-size:11px !important;font-weight:700;letter-spacing:0.5px;}
.b-normal  {background:#dcfce7;color:#15803d !important;}
.b-warning {background:#fef9c3;color:#854d0e !important;}
.b-critical{background:#fee2e2;color:#b91c1c !important;}
.b-failure {background:#fecaca;color:#7f1d1d !important;}

/* ── MODEL COMPARISON CARDS ── */
.model-card{
    background:#fff; border-radius:12px;
    padding:18px; border:1.5px solid #e2e8f0;
    box-shadow:0 1px 4px rgba(0,0,0,0.06);
    margin-bottom:10px; position:relative;
}
.model-card-header{font-size:13px !important; font-weight:700 !important;
                    color:#475569 !important; margin-bottom:10px;
                    text-transform:uppercase; letter-spacing:1px;}
.model-rul{font-size:32px !important; font-weight:900 !important; line-height:1;}
.model-sub{font-size:12px !important; color:#94a3b8 !important; margin-top:4px;}

/* ── LANDING ── */
.land{background:#fff;border-radius:12px;padding:32px;
       border:1px solid #e2e8f0;box-shadow:0 1px 4px rgba(0,0,0,0.06);}
.land-step{display:flex;align-items:flex-start;gap:14px;margin:14px 0;}
.step-num{background:#2563eb;color:#fff !important;border-radius:50%;
           width:28px;height:28px;flex-shrink:0;display:flex;
           align-items:center;justify-content:center;
           font-weight:700;font-size:13px !important;}
.step-txt{font-size:15px !important;color:#374151 !important;padding-top:3px;}

/* hide streamlit branding */
#MainMenu,footer,header{visibility:hidden;}
hr{border-color:#e2e8f0 !important;}
</style>
""", unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────────────────────
RUL_CAP = 125
SEQ_LEN = 30
COLUMNS = (['engine_id','cycle'] +
           [f'op_setting_{i}' for i in range(1,4)] +
           [f'sensor_{i}'     for i in range(1,22)])
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Model classes ─────────────────────────────────────────────────────────────
class GRURegressor(nn.Module):
    def __init__(self,input_size=23,hidden_size=64,num_layers=3,dropout=0.2):
        super().__init__()
        self.gru=nn.GRU(input_size,hidden_size,num_layers,batch_first=True,dropout=dropout)
        self.fc=nn.Linear(hidden_size,1)
    def forward(self,x):
        o,_=self.gru(x); return self.fc(o[:,-1,:]).squeeze(1)

class LSTMRegressor(nn.Module):
    def __init__(self,input_size=23,hidden_size=64,num_layers=3,dropout=0.2):
        super().__init__()
        self.lstm=nn.LSTM(input_size,hidden_size,num_layers,batch_first=True,dropout=dropout)
        self.fc=nn.Linear(hidden_size,1)
    def forward(self,x):
        o,_=self.lstm(x); return self.fc(o[:,-1,:]).squeeze(1)

# ── Helpers ───────────────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    with open("scaler.pkl","rb") as f:       sc=pickle.load(f)
    with open("feature_cols.pkl","rb") as f: fc=pickle.load(f)
    gm=GRURegressor().to(device)
    gm.load_state_dict(torch.load("best_gru_model.pth",map_location=device)); gm.eval()
    lm=LSTMRegressor().to(device)
    lm.load_state_dict(torch.load("best_lstm_model.pth",map_location=device)); lm.eval()
    return gm,lm,sc,fc

def get_alert(rul,wt,ct):
    if   rul<=0:  return "FAILURE",  "#dc2626","alert-failure", "failure", 4
    elif rul<ct:  return "CRITICAL", "#ef4444","alert-critical","critical",3
    elif rul<wt:  return "WARNING",  "#d97706","alert-warning", "warning", 2
    else:         return "NORMAL",   "#16a34a","alert-normal",  "normal",  1

def badge(name):
    css={"NORMAL":"b-normal","WARNING":"b-warning","CRITICAL":"b-critical","FAILURE":"b-failure"}
    icons={"NORMAL":"✅","WARNING":"⚠️","CRITICAL":"⚠️","FAILURE":"🚨"}
    return f'<span class="badge {css.get(name,"")}"> {icons.get(name,"")} {name}</span>'

def preprocess(raw,sc,feat):
    df=raw.copy()
    if df.shape[1]>26: df=df.iloc[:,:26]
    df.columns=COLUMNS
    df['source_file']="test.txt"
    df['engine_uid']="test.txt_"+df['engine_id'].astype(str)
    if 'sensor_16' in df.columns: df.drop(columns=['sensor_16'],inplace=True)
    df[feat]=sc.transform(df[feat])
    return df

def last_pred(df,feat,gm,lm):
    gp,lp,order=[],[],[]
    for eng in df['engine_uid'].unique():
        edf=df[df['engine_uid']==eng].copy()
        X=edf[feat].values
        if len(X)<SEQ_LEN:
            pad=np.repeat(X[[0]],SEQ_LEN-len(X),axis=0)
            seqs=np.expand_dims(np.vstack([pad,X]),0)
        else:
            seqs=np.array([X[i:i+SEQ_LEN] for i in range(len(X)-SEQ_LEN+1)])
        t=torch.tensor(seqs,dtype=torch.float32).to(device)
        with torch.no_grad():
            g=gm(t).cpu().numpy(); l=lm(t).cpu().numpy()
        gp.append(float(g[-1])*RUL_CAP); lp.append(float(l[-1])*RUL_CAP)
        order.append(eng)
    ga=np.clip(np.array(gp),0,RUL_CAP); la=np.clip(np.array(lp),0,RUL_CAP)
    ea=np.clip(0.6*ga+0.4*la,0,RUL_CAP)
    return ga,la,ea,order

def cycle_preds(edf,feat,gm,lm):
    X=edf[feat].values
    if len(X)<SEQ_LEN: return None,None,None,None
    seqs=np.array([X[i:i+SEQ_LEN] for i in range(len(X)-SEQ_LEN+1)])
    cycs=edf['cycle'].values[SEQ_LEN-1:]
    t=torch.tensor(seqs,dtype=torch.float32).to(device)
    with torch.no_grad():
        gp=np.clip(gm(t).cpu().numpy()*RUL_CAP,0,RUL_CAP)
        lp=np.clip(lm(t).cpu().numpy()*RUL_CAP,0,RUL_CAP)
    ep=np.clip(0.6*gp+0.4*lp,0,RUL_CAP)
    return cycs,gp,lp,ep

def clean_fig(w=11,h=4.5,bg="#ffffff"):
    fig,ax=plt.subplots(figsize=(w,h))
    fig.patch.set_facecolor(bg)
    ax.set_facecolor(bg)
    ax.tick_params(colors='#475569',labelsize=11)
    ax.xaxis.label.set_color('#475569'); ax.yaxis.label.set_color('#475569')
    ax.title.set_color('#0f172a')
    for s in ax.spines.values(): s.set_color('#e2e8f0'); s.set_linewidth(0.8)
    ax.grid(True,alpha=0.5,color='#f1f5f9',linestyle='--',linewidth=0.7)
    return fig,ax

# ── Load ──────────────────────────────────────────────────────────────────────
try:
    gru_model,lstm_model,scaler,feature_cols=load_artifacts(); models_ok=True
except Exception as e:
    models_ok=False; models_err=str(e)

# ── HEADER ────────────────────────────────────────────────────────────────────
st.markdown(f"""
<div class="top-bar">
    <div>{NASA_SVG}</div>
    <div style="flex:1">
        <div class="top-bar-title">⚙️ PrognosAI</div>
        <div class="top-bar-sub">AI-Driven Predictive Maintenance · NASA CMAPSS Turbofan Engine Dataset · PyTorch LSTM + GRU</div>
        <div style="margin-top:10px">
            <span class="top-pill"><span class="live-dot"></span>System Online</span>
            <span class="top-pill">LSTM + GRU + Ensemble</span>
            <span class="top-pill">RUL Cap: 125 cycles</span>
            <span class="top-pill">StandardScaler · L1Loss</span>
        </div>
    </div>
</div>""", unsafe_allow_html=True)

if not models_ok:
    st.error(f"❌ Model files not found. Place `best_gru_model.pth`, `best_lstm_model.pth`, `scaler.pkl`, `feature_cols.pkl` in same folder.\n\nError: `{models_err}`")
    st.stop()

# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"<div style='text-align:center;padding:10px 0 4px'>{NASA_SVG}</div>", unsafe_allow_html=True)
    st.markdown("<h3 style='text-align:center;color:#f1f5f9 !important;font-size:15px !important;letter-spacing:2px'>PROGNOSAI</h3>", unsafe_allow_html=True)
    st.markdown("<p style='text-align:center;color:#475569 !important;font-size:11px !important;margin-bottom:16px'>PREDICTIVE MAINTENANCE</p>", unsafe_allow_html=True)
    st.divider()

    st.markdown("### 📡 Upload Data")
    test_file = st.file_uploader("Test file (test_FDxxx.txt)",  type=["txt","csv"])
    rul_file  = st.file_uploader("RUL file  (RUL_FDxxx.txt)",   type=["txt","csv"])
    st.divider()

    st.markdown("### ⚙️ Settings")
    model_choice = st.selectbox("Active Model",
        ["Ensemble (0.6×GRU+0.4×LSTM)","GRU","LSTM"], index=0)
    st.markdown("**Alert Thresholds**")
    crit_t = st.slider("🔴 Critical (cycles)",  5,  50,  35)
    warn_t = st.slider("🟡 Warning  (cycles)", 20, 150, 85)
    st.divider()

    st.markdown("### 📊 Model Performance")
    st.markdown("""
| Model | RMSE | R² |
|---|---|---|
| GRU | 16.85 | 0.84 |
| LSTM | 17.70 | 0.82 |
| **Ensemble** | **16.66** | **0.84** |

**Test Set (Ensemble)**
- MAE: 17.09
- RMSE: 24.59
    """)

# ── LANDING ───────────────────────────────────────────────────────────────────
if test_file is None or rul_file is None:
    st.markdown("""<div class="land">
    <h2 style="color:#0f172a !important;font-size:20px !important;margin-bottom:8px">👈 Upload your files from the sidebar to begin</h2>
    <p style="color:#64748b !important;margin-bottom:20px">Upload the test data and RUL file to load engine predictions, charts, and alerts.</p>
    <div class="land-step"><div class="step-num">1</div><div class="step-txt">Upload <code>test_FD001.txt</code> — sensor data for the engine fleet (FD001 / FD002 / FD003 / FD004)</div></div>
    <div class="land-step"><div class="step-num">2</div><div class="step-txt">Upload the matching <code>RUL_FD001.txt</code> — ground truth remaining useful life values</div></div>
    <div class="land-step"><div class="step-num">3</div><div class="step-txt">Select an engine from the dropdown — view RUL prediction, health status, alerts and trend chart</div></div>
    <div class="land-step"><div class="step-num">4</div><div class="step-txt">Scroll down for the full fleet overview, model comparison and all charts</div></div>
    </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown('<div class="sec-title">🚨 Alert Level Reference</div>', unsafe_allow_html=True)
    c1,c2,c3,c4=st.columns(4)
    ref=[("--accent:#16a34a","✅ NORMAL",f"RUL > {warn_t} cycles","No action required","#16a34a"),
         ("--accent:#d97706","⚠️ WARNING",f"RUL {crit_t}–{warn_t}","Plan maintenance","#d97706"),
         ("--accent:#dc2626","⚠️ CRITICAL",f"RUL < {crit_t} cycles","Immediate action","#dc2626"),
         ("--accent:#991b1b","🚨 FAILURE","RUL ≤ 0 cycles","Engine has failed","#991b1b")]
    for col,(style,val,s1,s2,c_) in zip([c1,c2,c3,c4],ref):
        with col:
            st.markdown(f'<div class="card" style="{style}"><div class="card-lbl">Alert Level</div><div class="card-val" style="font-size:18px !important;color:{c_} !important">{val}</div><div class="card-sub">{s1}<br>{s2}</div></div>', unsafe_allow_html=True)
    st.stop()

# ── PROCESS ───────────────────────────────────────────────────────────────────
with st.spinner("⚡ Running model predictions..."):
    try:
        raw_df  = pd.read_csv(test_file, sep=r'\s+', header=None)
        rul_arr = np.loadtxt(rul_file)
        df_proc = preprocess(raw_df, scaler, feature_cols)
        ga,la,ea,eng_order = last_pred(df_proc, feature_cols, gru_model, lstm_model)
        total_eng = len(eng_order)
        rdf = pd.DataFrame({'engine_uid':eng_order,'GRU':ga.round(1),'LSTM':la.round(1),'Ensemble':ea.round(1)})
        rdf['eid'] = rdf['engine_uid'].apply(lambda x: int(x.rsplit('_',1)[1]))
    except Exception as e:
        st.error(f"❌ Error: {e}"); st.stop()

st.success(f"✅ {total_eng} engines loaded and predictions ready!")

# ── ENGINE SELECTOR ───────────────────────────────────────────────────────────
st.markdown('<div class="sec-title">🔍 Select Engine Unit</div>', unsafe_allow_html=True)
sel_id  = st.selectbox("Choose engine:", sorted(rdf['eid'].unique()),
                        format_func=lambda x: f"Engine #{x:03d}")
srow    = rdf[rdf['eid']==sel_id].iloc[0]
edf     = df_proc[df_proc['engine_uid']==srow['engine_uid']].sort_values('cycle')
cur_cyc = int(edf['cycle'].max())
gru_r   = float(srow['GRU'])
lstm_r  = float(srow['LSTM'])
ens_r   = float(srow['Ensemble'])

if   model_choice=="GRU":   cur_rul=gru_r;  ml="GRU"
elif model_choice=="LSTM":  cur_rul=lstm_r; ml="LSTM"
else:                       cur_rul=ens_r;  ml="Ensemble"

at,ac,acls,aname,alvl = get_alert(cur_rul,warn_t,crit_t)

# ── STATUS CARDS ─────────────────────────────────────────────────────────────
st.markdown('<div class="sec-title">📊 Engine Health Status</div>', unsafe_allow_html=True)
c1,c2,c3,c4,c5,c6 = st.columns(6)
status=[
    ("#2563eb", "Engine Unit",    f"#{sel_id:03d}",    "Selected unit"),
    ("#2563eb", "Current Cycle",  str(cur_cyc),        "Cycles elapsed"),
    (ac,        f"Predicted RUL", f"{cur_rul:.0f}",    f"{ml} · cycles left"),
    ("#2563eb", "GRU Prediction", f"{gru_r:.0f}",      "GRU model"),
    ("#2563eb", "LSTM Prediction",f"{lstm_r:.0f}",     "LSTM model"),
    (ac,        "Alert Status",   at,                  "Health classification"),
]
for col,(accent,lbl,val,sub) in zip([c1,c2,c3,c4,c5,c6],status):
    with col:
        fs="26px" if len(str(val))<=7 else "16px"
        st.markdown(f'<div class="card" style="--accent:{accent}"><div class="card-lbl">{lbl}</div><div class="card-val" style="font-size:{fs} !important;color:{accent} !important">{val}</div><div class="card-sub">{sub}</div></div>', unsafe_allow_html=True)

# ── ALERT BANNER ─────────────────────────────────────────────────────────────
c2c = max(0, cur_rul-crit_t); c2w = max(0, cur_rul-warn_t)
icons = {"normal":"✅","warning":"⚠️","critical":"🚨","failure":"🔴"}
if   cur_rul<=0:   msg=f"Engine <b>#{sel_id:03d}</b> has reached end-of-life at cycle <b>{cur_cyc}</b>. Immediate shutdown and maintenance required!"
elif cur_rul<crit_t: msg=f"Engine <b>#{sel_id:03d}</b> is at cycle <b>{cur_cyc}</b> with only <b>{cur_rul:.0f} cycles</b> remaining. Engine is in <b>CRITICAL ZONE</b>. Schedule maintenance <b>IMMEDIATELY</b>."
elif cur_rul<warn_t: msg=f"Engine <b>#{sel_id:03d}</b> is at cycle <b>{cur_cyc}</b> with <b>{cur_rul:.0f} cycles</b> remaining. Will reach critical zone in ~<b>{c2c:.0f} cycles</b>. Plan maintenance soon."
else:               msg=f"Engine <b>#{sel_id:03d}</b> is at cycle <b>{cur_cyc}</b> with <b>{cur_rul:.0f} cycles</b> remaining. Will enter warning zone in ~<b>{c2w:.0f} cycles</b>. No maintenance required."

st.markdown(f'<div class="alert-box {acls}"><div class="alert-icon">{icons.get(aname,"ℹ️")}</div><div>{msg}</div></div>', unsafe_allow_html=True)

# ── MODEL COMPARISON CARDS ────────────────────────────────────────────────────
st.markdown('<div class="sec-title">🤖 Model Comparison — All 3 Predictions</div>', unsafe_allow_html=True)
c1,c2,c3,c4 = st.columns(4)
models_info=[
    ("GRU Model",          gru_r,  "#2563eb","Val RMSE: 16.85  |  R²: 0.84"),
    ("LSTM Model",         lstm_r, "#7c3aed","Val RMSE: 17.70  |  R²: 0.82"),
    ("Ensemble (Best)",    ens_r,  "#059669","Val RMSE: 16.66  |  Test RMSE: 24.59"),
    ("Error (Ens vs GRU)", abs(ens_r-gru_r),"#dc2626","Difference in predictions"),
]
at_g,ac_g,_,an_g,_=get_alert(gru_r, warn_t,crit_t)
at_l,ac_l,_,an_l,_=get_alert(lstm_r,warn_t,crit_t)
at_e,ac_e,_,an_e,_=get_alert(ens_r, warn_t,crit_t)
alerts_mc=[badge(an_g),badge(an_l),badge(an_e),"—"]
for col,(lbl,val,col_,sub),bdg in zip([c1,c2,c3,c4],models_info,alerts_mc):
    with col:
        st.markdown(f"""<div class="model-card" style="border-top:4px solid {col_}">
            <div class="model-card-header">{lbl}</div>
            <div class="model-rul" style="color:{col_} !important">{val:.1f}</div>
            <div class="model-sub">cycles remaining</div>
            <div style="margin-top:8px;font-size:11px !important;color:#64748b !important">{sub}</div>
            <div style="margin-top:8px">{bdg}</div>
        </div>""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════
# CHARTS SECTION
# ═══════════════════════════════════════════════════════════
st.markdown("---")
st.markdown('<div class="sec-title">📈 Charts & Visualizations</div>', unsafe_allow_html=True)

tab1,tab2,tab3,tab4,tab5 = st.tabs([
    "📉 RUL Trend",
    "🥧 Fleet Distribution",
    "📊 Model Comparison",
    "📦 RUL Histogram",
    "🔥 All Engines Heatmap"
])

# ── TAB 1: RUL Trend Chart ────────────────────────────────────────────────────
with tab1:
    st.markdown("**Predicted RUL over all engine cycles — showing degradation trend**")
    cycs,gp_c,lp_c,ep_c = cycle_preds(edf, feature_cols, gru_model, lstm_model)

    if cycs is not None:
        if   model_choice=="GRU":  pl=gp_c
        elif model_choice=="LSTM": pl=lp_c
        else:                      pl=ep_c

        fig,ax = clean_fig(12,5)
        ax.fill_between(cycs, 0, crit_t, alpha=0.08, color='#dc2626', label='Critical Zone')
        ax.fill_between(cycs, crit_t, warn_t, alpha=0.06, color='#f59e0b', label='Warning Zone')
        ax.axhline(warn_t, color='#f59e0b',ls='--',lw=1.5, label=f'Warning ({warn_t})')
        ax.axhline(crit_t, color='#dc2626',ls='--',lw=1.5, label=f'Critical ({crit_t})')

        # Plot all 3 models lightly, highlight chosen
        ax.plot(cycs, gp_c, color='#93c5fd', lw=1.2, alpha=0.5, label='GRU')
        ax.plot(cycs, lp_c, color='#c4b5fd', lw=1.2, alpha=0.5, label='LSTM')
        ax.plot(cycs, ep_c, color='#6ee7b7', lw=1.2, alpha=0.5, label='Ensemble')
        ax.plot(cycs, pl,   color='#1d4ed8', lw=2.5, label=f'{ml} (Active)', zorder=5)

        ax.scatter([cur_cyc],[cur_rul], s=100, color=ac, zorder=6,
                   edgecolors='white', linewidths=1.5,
                   label=f"Now — Cycle {cur_cyc}, RUL≈{cur_rul:.0f}")
        ax.annotate(f"  Cycle {cur_cyc}\n  RUL: {cur_rul:.0f}",
                    xy=(cur_cyc,cur_rul),
                    xytext=(cur_cyc+max(len(cycs)*0.03,1), cur_rul+10),
                    fontsize=10, color='#374151',
                    arrowprops=dict(arrowstyle='->', color='#94a3b8', lw=1))

        ax.set_title(f"Engine #{sel_id:03d} — RUL Trend Over Cycles",
                     fontsize=14, fontweight='bold', pad=12)
        ax.set_xlabel("Cycle Number", fontsize=12)
        ax.set_ylabel("Predicted RUL (cycles)", fontsize=12)
        ax.set_ylim(bottom=-5)
        ax.legend(fontsize=10, loc='upper right', framealpha=0.9)
        st.pyplot(fig); plt.close()
    else:
        st.warning(f"Engine #{sel_id} has fewer than {SEQ_LEN} cycles.")

# ── TAB 2: Fleet Distribution — PIE + BAR animated ───────────────────────────
with tab2:
    st.markdown("**Fleet-wide health status distribution**")

    # Count alerts
    all_ruls = []
    for _,row in rdf.iterrows():
        r = float(row['Ensemble']) if "Ensemble" in model_choice else \
            float(row['GRU']) if model_choice=="GRU" else float(row['LSTM'])
        _,_,_,n,l = get_alert(r,warn_t,crit_t)
        all_ruls.append((n,l,r))

    nn=sum(1 for x in all_ruls if x[1]==1)
    nw=sum(1 for x in all_ruls if x[1]==2)
    nc=sum(1 for x in all_ruls if x[1]==3)
    nf=sum(1 for x in all_ruls if x[1]==4)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**🥧 Pie Chart — Alert Distribution**")
        labels=[f"Normal ({nn})",f"Warning ({nw})",f"Critical ({nc})",f"Failure ({nf})"]
        sizes=[nn,nw,nc,nf]
        colors_pie=['#22c55e','#f59e0b','#ef4444','#dc2626']
        explode=[0.02,0.04,0.06,0.08]

        fig,ax=plt.subplots(figsize=(6,5))
        fig.patch.set_facecolor('#ffffff')
        wedges,texts,autotexts=ax.pie(
            [s if s>0 else 0.001 for s in sizes],
            labels=labels, autopct='%1.1f%%',
            colors=colors_pie, explode=explode,
            startangle=90, pctdistance=0.82,
            textprops={'fontsize':12,'color':'#374151'},
            wedgeprops={'linewidth':2,'edgecolor':'white'}
        )
        for at_ in autotexts:
            at_.set_fontsize(11); at_.set_color('#1e293b')
        ax.set_title("Fleet Health Distribution", fontsize=14,
                     fontweight='bold', pad=12, color='#0f172a')
        centre=plt.Circle((0,0),0.55,fc='white')
        ax.add_artist(centre)
        ax.text(0,0,f"{total_eng}\nEngines",ha='center',va='center',
                fontsize=13,fontweight='bold',color='#1e293b')
        st.pyplot(fig); plt.close()

    with col2:
        st.markdown("**📊 Bar Chart — Engine Count by Status**")
        fig,ax=clean_fig(6,5)
        cats=['Normal','Warning','Critical','Failure']
        vals_=[nn,nw,nc,nf]
        bar_cols=['#22c55e','#f59e0b','#ef4444','#dc2626']
        bars=ax.bar(cats,vals_,color=bar_cols,width=0.55,
                    edgecolor='white',linewidth=1.5,zorder=3)
        for bar,v,c in zip(bars,vals_,bar_cols):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.3,
                    str(v), ha='center', va='bottom',
                    fontsize=13, fontweight='bold', color=c)
        ax.set_title("Engines by Alert Level", fontsize=14,
                     fontweight='bold', pad=12, color='#0f172a')
        ax.set_ylabel("Number of Engines", fontsize=12)
        ax.set_ylim(0, max(vals_+[1])*1.25)
        ax.tick_params(labelsize=12)
        st.pyplot(fig); plt.close()

# ── TAB 3: Model Comparison Bar Chart ────────────────────────────────────────
with tab3:
    st.markdown("**Side-by-side comparison of all 3 models on the selected engine**")

    col1,col2 = st.columns(2)

    with col1:
        st.markdown("**Predicted RUL — All 3 Models**")
        fig,ax=clean_fig(6,4.5)
        mnames=['GRU','LSTM','Ensemble']
        mvals=[gru_r,lstm_r,ens_r]
        mcols=['#3b82f6','#8b5cf6','#10b981']
        bars=ax.bar(mnames,mvals,color=mcols,width=0.5,
                    edgecolor='white',linewidth=1.5,zorder=3)
        for bar,v,c in zip(bars,mvals,mcols):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
                    f"{v:.1f}", ha='center', va='bottom',
                    fontsize=13, fontweight='bold', color=c)
        ax.axhline(warn_t,color='#f59e0b',ls='--',lw=1.5,label=f'Warning ({warn_t})',zorder=4)
        ax.axhline(crit_t,color='#dc2626',ls='--',lw=1.5,label=f'Critical ({crit_t})',zorder=4)
        ax.set_title(f"Engine #{sel_id:03d} — RUL by Model",fontsize=13,fontweight='bold',pad=10)
        ax.set_ylabel("Predicted RUL (cycles)",fontsize=11)
        ax.set_ylim(0,RUL_CAP*1.2); ax.tick_params(labelsize=12)
        ax.legend(fontsize=10)
        st.pyplot(fig); plt.close()

    with col2:
        st.markdown("**Validation Performance Metrics**")
        fig,ax=clean_fig(6,4.5)
        val_rmse=[16.85,17.70,16.66]
        val_r2  =[0.84, 0.82, 0.84]
        x=np.arange(3); w=0.35
        b1=ax.bar(x-w/2, val_rmse, w, label='Val RMSE', color='#3b82f6',
                  edgecolor='white',linewidth=1.5,zorder=3)
        ax2t=ax.twinx()
        b2=ax2t.bar(x+w/2, val_r2, w, label='Val R²', color='#10b981',
                    edgecolor='white',linewidth=1.5,zorder=3)
        for bar,v in zip(b1,val_rmse):
            ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+0.2,
                    f"{v:.2f}",ha='center',va='bottom',fontsize=11,fontweight='bold',color='#2563eb')
        for bar,v in zip(b2,val_r2):
            ax2t.text(bar.get_x()+bar.get_width()/2,bar.get_height()+0.01,
                      f"{v:.2f}",ha='center',va='bottom',fontsize=11,fontweight='bold',color='#059669')
        ax.set_xticks(x); ax.set_xticklabels(['GRU','LSTM','Ensemble'],fontsize=12)
        ax.set_ylabel("RMSE (lower = better)",fontsize=11,color='#2563eb')
        ax2t.set_ylabel("R² Score (higher = better)",fontsize=11,color='#059669')
        ax.tick_params(labelsize=11); ax2t.tick_params(labelsize=11)
        ax.set_title("Validation Set Performance",fontsize=13,fontweight='bold',pad=10)
        lines=[mpatches.Patch(color='#3b82f6',label='RMSE'),
               mpatches.Patch(color='#10b981',label='R² Score')]
        ax.legend(handles=lines,fontsize=10,loc='upper right')
        ax.set_facecolor('#ffffff'); ax2t.set_facecolor('#ffffff')
        for s in ax2t.spines.values(): s.set_color('#e2e8f0')
        st.pyplot(fig); plt.close()

# ── TAB 4: RUL Histogram ──────────────────────────────────────────────────────
with tab4:
    st.markdown("**Distribution of predicted RUL across the entire fleet**")
    fig,ax=clean_fig(11,4.5)

    ens_ruls=rdf['Ensemble'].values
    n_bins=30

    n,bins,patches=ax.hist(ens_ruls,bins=n_bins,edgecolor='white',
                            linewidth=0.8,zorder=3)
    # Color bars by zone
    for patch,left,right in zip(patches,bins[:-1],bins[1:]):
        mid=(left+right)/2
        if   mid<=crit_t: patch.set_facecolor('#ef4444')
        elif mid<=warn_t: patch.set_facecolor('#f59e0b')
        else:             patch.set_facecolor('#22c55e')

    ax.axvline(crit_t,color='#dc2626',ls='--',lw=2,label=f'Critical ({crit_t})')
    ax.axvline(warn_t,color='#f59e0b',ls='--',lw=2,label=f'Warning ({warn_t})')
    ax.axvline(np.mean(ens_ruls),color='#2563eb',ls='-',lw=2,
               label=f'Mean RUL: {np.mean(ens_ruls):.1f}')

    ax.set_title("Fleet RUL Distribution — Ensemble Model",fontsize=14,
                 fontweight='bold',pad=12)
    ax.set_xlabel("Predicted RUL (cycles)",fontsize=12)
    ax.set_ylabel("Number of Engines",fontsize=12)
    ax.legend(fontsize=11)
    ax.tick_params(labelsize=11)

    legend_patches=[
        mpatches.Patch(color='#ef4444',label=f'Critical Zone (RUL < {crit_t})'),
        mpatches.Patch(color='#f59e0b',label=f'Warning Zone ({crit_t}–{warn_t})'),
        mpatches.Patch(color='#22c55e',label=f'Normal Zone (RUL > {warn_t})')
    ]
    ax.legend(handles=legend_patches,fontsize=10,loc='upper left')
    st.pyplot(fig); plt.close()

    # Stats row
    col1,col2,col3,col4=st.columns(4)
    stats=[
        ("#2563eb","Mean RUL",     f"{np.mean(ens_ruls):.1f}","across all engines"),
        ("#2563eb","Median RUL",   f"{np.median(ens_ruls):.1f}","50th percentile"),
        ("#dc2626","Min RUL",      f"{np.min(ens_ruls):.1f}","most critical engine"),
        ("#16a34a","Max RUL",      f"{np.max(ens_ruls):.1f}","healthiest engine"),
    ]
    for col,(accent,lbl,val,sub) in zip([col1,col2,col3,col4],stats):
        with col:
            st.markdown(f'<div class="card" style="--accent:{accent}"><div class="card-lbl">{lbl}</div><div class="card-val" style="color:{accent} !important">{val}</div><div class="card-sub">{sub}</div></div>', unsafe_allow_html=True)

# ── TAB 5: All Engines Heatmap ────────────────────────────────────────────────
with tab5:
    st.markdown("**RUL heatmap across all engines — GRU vs LSTM vs Ensemble**")

    # Sort engines by ensemble RUL
    sorted_rdf = rdf.sort_values('Ensemble').reset_index(drop=True)
    n_show = min(50, len(sorted_rdf))
    sorted_rdf = sorted_rdf.head(n_show)

    fig,axes=plt.subplots(1,3,figsize=(14,max(4,n_show*0.22)))
    fig.patch.set_facecolor('#ffffff')
    fig.suptitle("Engine RUL Heatmap — All Models (sorted by Ensemble RUL)",
                 fontsize=14,fontweight='bold',y=1.02,color='#0f172a')

    for ax_,col_name,title,cmap_ in zip(
        axes,['GRU','LSTM','Ensemble'],
        ['GRU Model','LSTM Model','Ensemble Model'],
        ['Blues','Purples','Greens']
    ):
        data=sorted_rdf[col_name].values.reshape(-1,1)
        im=ax_.imshow(data,aspect='auto',cmap=cmap_,vmin=0,vmax=RUL_CAP)
        ax_.set_title(title,fontsize=12,fontweight='bold',color='#0f172a',pad=6)
        ax_.set_xticks([]); ax_.set_xlabel("RUL",fontsize=10)
        ax_.set_yticks(range(n_show))
        ax_.set_yticklabels([f"#{int(r)}" for r in sorted_rdf['eid']],fontsize=8)
        plt.colorbar(im,ax=ax_,fraction=0.046,pad=0.04,
                     label='RUL (cycles)')

        # Add critical/warning lines
        for i,val in enumerate(sorted_rdf[col_name].values):
            color='#dc2626' if val<crit_t else '#f59e0b' if val<warn_t else '#16a34a'
            ax_.add_patch(plt.Rectangle((-0.5,i-0.5),1,1,
                          fill=False,edgecolor=color,lw=1.5))

    plt.tight_layout()
    st.pyplot(fig); plt.close()

# ── FLEET TABLE ───────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown('<div class="sec-title">🏭 Fleet Health Overview — All Engines</div>', unsafe_allow_html=True)

# Summary cards
c1,c2,c3,c4=st.columns(4)
all_ens=[float(r['Ensemble']) for _,r in rdf.iterrows()]
nn_=sum(1 for v in all_ens if v>=warn_t)
nw_=sum(1 for v in all_ens if crit_t<=v<warn_t)
nc_=sum(1 for v in all_ens if 0<v<crit_t)
nf_=sum(1 for v in all_ens if v<=0)
for col,(lbl,val,c_) in zip([c1,c2,c3,c4],[
    ("✅ Normal", nn_,"#16a34a"),("⚠️ Warning",nw_,"#d97706"),
    ("⚠️ Critical",nc_,"#dc2626"),("🚨 Failure",nf_,"#991b1b")]):
    with col:
        st.markdown(f'<div class="card" style="--accent:{c_}"><div class="card-val" style="color:{c_} !important">{val}</div><div class="card-lbl">{lbl}</div></div>', unsafe_allow_html=True)

st.markdown(" ")

# HTML fleet table
rows_html=""
for _,row in rdf.sort_values('Ensemble').iterrows():
    eid_=int(row['eid']); gr_=float(row['GRU']); lr_=float(row['LSTM']); er_=float(row['Ensemble'])
    at_,ac_,_,an_,lvl_=get_alert(er_,warn_t,crit_t)
    rec={'NORMAL':f'Operating normally — {max(0,er_-warn_t):.0f} cycles to warning',
         'WARNING':f'Plan maintenance — {max(0,er_-crit_t):.0f} cycles to critical',
         'CRITICAL':'Schedule maintenance IMMEDIATELY',
         'FAILURE':'Engine has failed — shutdown required'}.get(an_,'—')
    rows_html+=f"""<tr>
        <td><b style="color:#2563eb">#{eid_:03d}</b></td>
        <td style="color:#1e40af;font-weight:600">{gr_:.1f}</td>
        <td style="color:#5b21b6;font-weight:600">{lr_:.1f}</td>
        <td style="font-weight:700;color:{ac_}">{er_:.1f}</td>
        <td>{badge(an_)}</td>
        <td style="color:#475569;font-size:13px !important">{rec}</td>
    </tr>"""

st.markdown(f"""
<div style="overflow-x:auto;max-height:400px;overflow-y:auto;
            border:1px solid #e2e8f0;border-radius:10px;background:#fff">
<table class="ftbl">
    <thead><tr>
        <th>Engine</th><th>GRU RUL</th><th>LSTM RUL</th>
        <th>Ensemble RUL</th><th>Status</th><th>Recommendation</th>
    </tr></thead>
    <tbody>{rows_html}</tbody>
</table></div>""", unsafe_allow_html=True)

# ── FOOTER ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""<div style="text-align:center;padding:16px 0;color:#94a3b8;font-size:13px">
PrognosAI &nbsp;·&nbsp; AI-Driven Predictive Maintenance &nbsp;·&nbsp;
NASA CMAPSS Turbofan Dataset &nbsp;·&nbsp;
PyTorch · StandardScaler · L1Loss · RUL Cap 125
</div>""", unsafe_allow_html=True)