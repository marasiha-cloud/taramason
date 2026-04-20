"""
BIST Tarama Sistemi — Web Uygulaması
Flask backend: tüm API çağrıları sunucu tarafında yapılır.
"""

import os, json, time, threading, warnings
from datetime import datetime
import logging
logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)
warnings.filterwarnings('ignore')

from flask import Flask, render_template, jsonify, request, Response, stream_with_context

app = Flask(__name__)
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'bist-tarama-2024')

# ─── Global durum ────────────────────────────────────────────────────────────
_S = {
    'running': False, 'completed': False, 'initialized': False,
    'progress': 0, 'total': 0, 'stock': '',
    'results': [], 'logs': [], 'error': None,
}
_lock = threading.Lock()
_libs = {}


def _set(k, v):
    with _lock: _S[k] = v

def _push_log(msg, level='info'):
    ts  = datetime.now().strftime('%H:%M:%S')
    with _lock:
        _S['logs'].append({'t': ts, 'msg': msg, 'lv': level})
        if len(_S['logs']) > 3000:
            _S['logs'] = _S['logs'][-1500:]

def _push_result(r):
    with _lock: _S['results'].append(r)

# ─── Kütüphane yükleme ───────────────────────────────────────────────────────
def init_libs():
    _push_log('Kütüphaneler yükleniyor...', 'info')
    try:
        import pandas as pd, numpy as np
        from tvDatafeed import TvDatafeed, Interval
        from tradingview_screener import get_all_symbols

        _libs['pd'] = pd
        _libs['np'] = np
        _libs['Interval'] = Interval

        _push_log('TvDatafeed bağlanıyor...', 'info')
        _libs['tv'] = TvDatafeed()
        _push_log('TvDatafeed bağlandı ✓', 'ok')

        _push_log('BIST hisse listesi alınıyor...', 'info')
        syms = get_all_symbols(market='turkey')
        hisseler = sorted([s.replace('BIST:', '') for s in syms])
        _libs['hisseler'] = hisseler
        _push_log(f'{len(hisseler)} hisse yüklendi ✓', 'ok')
        _set('initialized', True)

    except Exception as e:
        _push_log(f'HATA: {e}', 'err')
        _set('error', str(e))

# ════════════════════════════════════════════════════════════════════════════
#  TEKNİK GÖSTERGELER
# ════════════════════════════════════════════════════════════════════════════
def calc_indicators(data):
    pd = _libs['pd']; np = _libs['np']
    c = data['Close']; h = data['High']; l = data['Low']; o = data['Open']

    for span, name in [(8,'EMA8'),(10,'EMA10'),(21,'EMA21'),(50,'EMA50'),(200,'EMA200')]:
        data[name] = c.ewm(span=span, adjust=False).mean()
    data['EMA_H'] = h.ewm(span=2, adjust=False).mean()
    data['EMA_L'] = l.ewm(span=2, adjust=False).mean()

    delta = c.diff(); gain = delta.where(delta>0,0).rolling(14).mean()
    loss  = (-delta.where(delta<0,0)).rolling(14).mean()
    data['RSI'] = 100 - (100 / (1 + gain / loss.replace(0, 1e-9)))
    data['RSI_SMA'] = data['RSI'].rolling(14).mean()

    e12 = c.ewm(span=12,adjust=False).mean(); e26 = c.ewm(span=26,adjust=False).mean()
    data['MACD'] = e12 - e26
    data['SIG']  = data['MACD'].ewm(span=9,adjust=False).mean()
    data['HIST'] = data['MACD'] - data['SIG']

    tr = pd.concat([h-l, abs(h-c.shift(1)), abs(l-c.shift(1))], axis=1).max(axis=1)
    data['ATR_P'] = tr.rolling(14).mean() / c * 100

    rng = h - l
    data['BODY']  = abs(c - o)
    data['BP']    = data['BODY'] / (rng + 1e-9) * 100
    data['LWICK'] = o.where(c>=o,c) - l
    data['LWP']   = data['LWICK'] / (rng + 1e-9) * 100
    data['CPOS']  = (c - l) / (rng + 1e-9) * 100
    data['RANGE'] = rng

    mid = c.rolling(20).mean(); sd = c.rolling(20).std()
    data['BB_U'] = mid + 2*sd; data['BB_L'] = mid - 2*sd
    data['BB_W'] = (data['BB_U'] - data['BB_L']) / mid * 100

    for n, name in [(10,'VA10'),(20,'VA20'),(50,'VA50')]:
        data[name] = data['Volume'].rolling(n).mean()
    data['CHG'] = c.pct_change() * 100
    data['H52'] = h.rolling(252, min_periods=60).max()
    data['L52'] = l.rolling(252, min_periods=60).min()
    return data

def get_interval(k):
    I = _libs['Interval']
    return {
        '15m': I.in_15_minute, '30m': I.in_30_minute,
        '45m': I.in_45_minute, '1h':  I.in_1_hour,
        '2h':  I.in_2_hour,   '4h':  I.in_4_hour,
        '1d':  I.in_daily,    '1w':  I.in_weekly,
    }.get(k, I.in_daily)

# ════════════════════════════════════════════════════════════════════════════
#  PATTERN 1 — VCP
# ════════════════════════════════════════════════════════════════════════════
def check_vcp(data, lb=60, mc=3):
    if len(data) < 220: return None
    win = data.iloc[-(lb+2):-1].reset_index(drop=True)
    H, L = win['High'].values, win['Low'].values
    n = len(win)

    pivots = []
    for i in range(3, n-3):
        if H[i] == max(H[max(0,i-3):i+4]):
            if pivots and i - pivots[-1][0] < 5:
                if H[i] > pivots[-1][1]: pivots[-1] = (i, H[i])
            else:
                pivots.append((i, H[i]))
    if len(pivots) < mc: return None

    ctrs = []
    for k in range(len(pivots)-1):
        i1,h1 = pivots[k]; i2,h2 = pivots[k+1]
        sl = min(L[i1:i2+1])
        ctrs.append({'h1':h1,'h2':h2,'sl':sl,'dd':(h1-sl)/h1*100,'i1':i1,'i2':i2})

    best = []
    for s in range(len(ctrs)):
        seq = [ctrs[s]]
        for j in range(s+1, len(ctrs)):
            if ctrs[j]['dd'] < seq[-1]['dd'] * 0.85: seq.append(ctrs[j])
            else: break
        if len(seq) >= mc-1 and len(seq) > len(best): best = seq
    if len(best) < mc-1: return None

    ch = best[-1]['h2']; cl = best[-1]['sl']
    bL = data.iloc[-1]; bP = data.iloc[-2]
    if not (bP['Close'] < ch < bL['Close']): return None
    kp = (bL['Close'] - ch) / ch * 100
    if kp > 12: return None

    s = 40
    if bL['Close'] > bL['EMA200']: s += 15
    vr = bL['Volume'] / bL['VA20'] if bL['VA20'] > 0 else 0
    if vr >= 2: s += 20
    elif vr >= 1.5: s += 15
    elif vr >= 1: s += 5
    rsi = bL['RSI']
    if 50 <= rsi <= 75: s += 10
    elif rsi >= 45: s += 5
    if bL['MACD'] > bL['SIG']: s += 10
    if bL['EMA8'] > bL['EMA21'] > bL['EMA50']: s += 10

    if s < 60: return None
    stp = (bL['Close'] - cl) / bL['Close'] * 100
    return {'desen':'VCP','skor':s,'fiyat':round(float(bL['Close']),4),
            'deg':round(float(bL['CHG']),2),'rsi':round(float(rsi),1),
            'hx':round(float(vr),1),
            'sinyal':f"{len(best)} daralma | Vol:{vr:.1f}x | +%{kp:.2f} | Stop:{cl:.2f}(%{stp:.1f})"}

# ════════════════════════════════════════════════════════════════════════════
#  PATTERN 2 — BUILD UP
# ════════════════════════════════════════════════════════════════════════════
def check_buildup(data, lb=20):
    if len(data) < 60: return None
    win = data.iloc[-(lb+2):-1]
    bH = win['High'].max(); bL2 = win['Low'].min()
    br = (bH - bL2) / bL2 * 100
    if br > 15: return None
    e21 = win['EMA21'].iloc[-1]
    if e21 > 0 and (win['Close'].iloc[-1] - e21) / e21 * 100 < -10: return None

    half = len(win) // 2
    vF = win['Volume'].iloc[:half].mean(); vL2 = win['Volume'].iloc[half:].mean()
    bbN = win['BB_W'].iloc[-3:].mean(); bbP = win['BB_W'].iloc[:10].mean()

    bLast = data.iloc[-1]; bPrev = data.iloc[-2]
    if not (bPrev['Close'] <= bH < bLast['Close']): return None
    kp = (bLast['Close'] - bH) / bH * 100
    if kp > 10: return None

    s = 40
    if bLast['Close'] > bLast['EMA200']: s += 7
    if bLast['Close'] > bLast['EMA50']:  s += 7
    if vL2 < vF: s += 10
    vr = bLast['Volume'] / bLast['VA20'] if bLast['VA20'] > 0 else 0
    if vr >= 2: s += 20
    elif vr >= 1.3: s += 12
    elif vr >= 1: s += 5
    if bbN < bbP * 0.8: s += 10
    rsi = bLast['RSI']
    if 45 <= rsi <= 70: s += 10
    if bLast['MACD'] > bLast['SIG']: s += 8

    if s < 60: return None
    stp = (bLast['Close'] - bL2) / bLast['Close'] * 100
    return {'desen':'BUILD UP','skor':s,'fiyat':round(float(bLast['Close']),4),
            'deg':round(float(bLast['CHG']),2),'rsi':round(float(rsi),1),'hx':round(float(vr),1),
            'sinyal':f"Bant:%{br:.1f} | Vol:{vr:.1f}x | +%{kp:.2f} | Stop:{bL2:.2f}(%{stp:.1f})"}

# ════════════════════════════════════════════════════════════════════════════
#  PATTERN 3 — STOPPING VOLUME
# ════════════════════════════════════════════════════════════════════════════
def check_sv(data, vm=2.0, lb=20):
    if len(data) < 50: return None
    sv = data.iloc[-2]; cf = data.iloc[-1]
    if sv['VA20'] <= 0: return None
    vr = sv['Volume'] / sv['VA20']
    if vr < vm: return None
    if sv['BP'] > 40: return None
    if sv['LWP'] < 30: return None
    if sv['CPOS'] < 50: return None
    if cf['Close'] <= sv['Close'] or cf['Close'] < cf['Open']: return None
    trend = data.iloc[-(lb+2):-2]['Close']
    if len(trend) < 5: return None
    dd = (trend.iloc[0] - trend.min()) / trend.iloc[0] * 100
    if dd < 5: return None

    s = 40
    if vr >= 4: s += 20
    elif vr >= 3: s += 15
    else: s += 10
    if sv['BP'] <= 15: s += 15
    elif sv['BP'] <= 25: s += 10
    else: s += 5
    if sv['LWP'] >= 50: s += 10
    elif sv['LWP'] >= 35: s += 6
    cp = (cf['Close'] - sv['Close']) / sv['Close'] * 100
    if cp >= 2: s += 10
    elif cp >= 1: s += 5
    if sv['RSI'] < 30 and cf['RSI'] > sv['RSI']: s += 10
    elif sv['RSI'] < 40 and cf['RSI'] > sv['RSI']: s += 6

    if s < 60: return None
    stop = sv['Low'] * 0.98
    return {'desen':'STOP VOL','skor':s,'fiyat':round(float(cf['Close']),4),
            'deg':round(float(cf['CHG']),2),'rsi':round(float(cf['RSI']),1),'hx':round(float(vr),1),
            'sinyal':f"Hacim:{vr:.1f}x | Gövde:%{sv['BP']:.0f} | Onay:+%{cp:.2f} | Stop:{stop:.2f}"}

# ════════════════════════════════════════════════════════════════════════════
#  PATTERN 4 — DÜŞEN TREND KIRILIMI
# ════════════════════════════════════════════════════════════════════════════
def _trend_level(H, L, mx, log_scale):
    import numpy as np
    n = len(H); gap = 2
    if mx > n-gap-1: mx = n-gap-1
    h1=0;th1=0; h2=0;th2=0; l1=1e15;tl1=0; l2=1e15;tl2=0

    for i in range(mx+gap, gap-1, -1):
        idx = n-1-i
        if idx<0 or idx>=n: continue
        if H[idx]>h1: h1=H[idx]; th1=i
        if L[idx]<l1: l1=L[idx]; tl1=i

    ht1h=th1/2; ht1l=tl1/2
    for i in range(mx+gap, gap-1, -1):
        idx=n-1-i
        if idx<0 or idx>=n: continue
        if i<min(tl1,ht1h) and H[idx]>h2: h2=H[idx]; th2=i
        if i<min(th1,ht1l) and L[idx]<l2: l2=L[idx]; tl2=i

    fn=round(mx/2.9)
    if th2<=gap:
        for i in range(gap, fn+gap):
            idx=n-1-i
            if 0<=idx<n and H[idx]>h2: h2=H[idx]; th2=i

    def lvl(p1,p2,t1,t2):
        if t1==t2 or p1<=0 or p2<=0: return p1
        if log_scale:
            t=t1-t2; sl=(np.log10(p1)-np.log10(p2))/(0-t)
            return 10**(sl*t1+np.log10(p1))
        else:
            sl=(p2-p1)/(t1-t2); return sl*0+p1
    return {'res':lvl(h1,h2,th1,th2),'h1':h1,'h2':h2,'down':h1>h2>0}

def check_dtk(data, mx=300, log_scale=True):
    if len(data) < mx+10: return None
    H=data['EMA_H'].values; L=data['EMA_L'].values
    td = _trend_level(H,L,mx,log_scale)
    if not td['down'] or td['res']<=0: return None
    tdP = _trend_level(H[:-1],L[:-1],mx,log_scale)
    bL=data.iloc[-1]; bP=data.iloc[-2]
    if not (bP['Close']<tdP['res'] and bL['Close']>td['res']): return None
    kp=(bL['Close']-td['res'])/td['res']*100
    s=40
    vr=bL['Volume']/bL['VA20'] if bL['VA20']>0 else 0
    if vr>=1.2: s+=20
    elif vr>=0.8: s+=10
    if bL['MACD']>bL['SIG']: s+=15
    elif bL['HIST']>bP['HIST']: s+=8
    rsi=bL['RSI']
    if 30<rsi<70: s+=10
    elif rsi>=70: s-=5
    if bL['EMA8']>bL['EMA21']: s+=10
    if bL['EMA21']>bL['EMA50']: s+=5
    if s<55: return None
    egim=(td['h2']-td['h1'])/td['h1']*100 if td['h1']>0 else 0
    return {'desen':'DTK','skor':s,'fiyat':round(float(bL['Close']),4),
            'deg':round(float(bL['CHG']),2),'rsi':round(float(rsi),1),'hx':round(float(vr),1),
            'sinyal':f"Trend:{td['res']:.2f} | +%{kp:.2f} | Vol:{vr:.1f}x | Eğim:%{egim:.1f}"}

# ════════════════════════════════════════════════════════════════════════════
#  PATTERN 5 — RSI
# ════════════════════════════════════════════════════════════════════════════
def check_rsi(data, rmin=30, rmax=70):
    if len(data)<30: return None
    bL=data.iloc[-1]; bP=data.iloc[-2]
    r=bL['RSI']; rs=bL['RSI_SMA']; rp=bP['RSI']; rsp=bP['RSI_SMA']
    if any(map(lambda x: x!=x, [r,rs,rp,rsp])): return None
    if not (rmin<=r<=rmax): return None
    if r<rs: return None
    durum = "SMA'yı Yukarı Kesti ✅" if r>rs and rp<rsp else "SMA Üstünde ↑"
    vr=bL['Volume']/bL['VA20'] if bL['VA20']>0 else 0
    return {'desen':'RSI','skor':round(float(r)),'fiyat':round(float(bL['Close']),4),
            'deg':round(float(bL['CHG']),2),'rsi':round(float(r),1),'hx':round(float(vr),1),
            'sinyal':f"RSI:{r:.1f} | SMA:{rs:.1f} | {durum}"}

# ════════════════════════════════════════════════════════════════════════════
#  PATTERN 6 — VOLUME SPIKE
# ════════════════════════════════════════════════════════════════════════════
def check_vol_spike(data, thr=2.5, min_s=75):
    if len(data)<30: return None
    bL=data.iloc[-1]; bP=data.iloc[-2]; bP2=data.iloc[-3]
    if bL['VA20']<=0: return None
    vr=bL['Volume']/bL['VA20']
    if vr<thr or bL['Close']<=bP['Close']: return None
    s=25
    rng=bL['High']-bL['Low']; cp=(bL['Close']-bL['Low'])/rng if rng>0 else 0
    if cp>0.75: s+=5
    if bL['EMA8']>bL['EMA21']: s+=10
    if bL['EMA21']>bL['EMA50']: s+=5
    if bL['Close']>bL['EMA8'] and bL['Close']>bL['EMA21']: s+=5
    rsi=bL['RSI']
    if 40<=rsi<=70: s+=10
    elif 30<=rsi<40: s+=5
    if bL['MACD']>0 and bL['MACD']>bL['SIG']: s+=10
    elif bL['MACD']>bL['SIG']: s+=5
    if bL['VA50']>0 and bL['Volume']>bL['VA50']*2: s+=10
    if bL['Close']>bP['Close']>bP2['Close']: s+=5
    if s<min_s: return None
    stop=float(bL['EMA10']) if not bL['EMA10'] != bL['EMA10'] else bL['Close']*0.97
    return {'desen':'VOL SPIKE','skor':s,'fiyat':round(float(bL['Close']),4),
            'deg':round(float(bL['CHG']),2),'rsi':round(float(rsi),1),'hx':round(float(vr),1),
            'sinyal':f"Hacim:{vr:.1f}x | RSI:{rsi:.1f} | Stop(EMA10):{stop:.2f}"}

# ════════════════════════════════════════════════════════════════════════════
#  SCAN RUNNERS
# ════════════════════════════════════════════════════════════════════════════
def _fetch(hisse, interval, n_bars=600):
    tv=_libs['tv']
    data=tv.get_hist(symbol=hisse,exchange='BIST',interval=interval,n_bars=n_bars)
    if data is None or len(data)<60: return None
    data.rename(columns={'open':'Open','high':'High','low':'Low','close':'Close','volume':'Volume'},inplace=True)
    data=data.reset_index()
    return calc_indicators(data)

def run_vcp_scan(p):
    iv=get_interval(p.get('interval','1d')); hisseler=_libs['hisseler']
    _set('total',len(hisseler)); _set('progress',0)
    scan_vcp=p.get('scan_vcp',True); scan_bu=p.get('scan_bu',True); scan_sv=p.get('scan_sv',True)
    vcpLB=int(p.get('vcp_lb',60)); vcpMC=int(p.get('vcp_mc',3))
    buLB=int(p.get('bu_lb',20)); svVM=float(p.get('sv_vm',2.0)); svTL=int(p.get('sv_tl',20))

    for i,h in enumerate(hisseler):
        if not _S['running']: break
        _set('progress',i+1); _set('stock',h)
        try:
            data=_fetch(h,iv)
            if data is None: continue
            hit=None
            if scan_vcp: hit=hit or check_vcp(data,vcpLB,vcpMC)
            if scan_bu:  hit=hit or check_buildup(data,buLB)
            if scan_sv:  hit=hit or check_sv(data,svVM,svTL)
            if hit:
                hit['hisse']=h; _push_result(hit)
                _push_log(f"{hit['desen']}: {h} — Skor:{hit['skor']}",  'ok')
        except Exception: pass

    _set('completed',True); _set('running',False)
    _push_log(f"✅ Tamamlandı. {len(_S['results'])} sinyal bulundu.",'ok')

def run_dtk_scan(p):
    iv=get_interval(p.get('interval','1d')); hisseler=_libs['hisseler']
    mx=int(p.get('mx',300)); log_s=bool(p.get('logarithmic',True))
    _set('total',len(hisseler)); _set('progress',0)
    for i,h in enumerate(hisseler):
        if not _S['running']: break
        _set('progress',i+1); _set('stock',h)
        try:
            data=_fetch(h,iv,500)
            if data is None: continue
            hit=check_dtk(data,mx,log_s)
            if hit:
                hit['hisse']=h; _push_result(hit)
                _push_log(f"DTK: {h} — Skor:{hit['skor']}",'ok')
        except Exception: pass
    _set('completed',True); _set('running',False)
    _push_log(f"✅ Tamamlandı. {len(_S['results'])} sinyal.",'ok')

def run_rsi_scan(p):
    iv=get_interval(p.get('interval','1d')); hisseler=_libs['hisseler']
    rmin=float(p.get('rsi_min',30)); rmax=float(p.get('rsi_max',70))
    nb={'15m':100,'30m':120,'1h':150,'4h':200,'1d':400,'1w':150}.get(p.get('interval','1d'),400)
    _set('total',len(hisseler)); _set('progress',0)
    for i,h in enumerate(hisseler):
        if not _S['running']: break
        _set('progress',i+1); _set('stock',h)
        try:
            data=_fetch(h,iv,nb)
            if data is None: continue
            hit=check_rsi(data,rmin,rmax)
            if hit:
                hit['hisse']=h; _push_result(hit)
                _push_log(f"RSI: {h} — {hit['sinyal'][:40]}",'ok')
        except Exception: pass
    _set('completed',True); _set('running',False)
    _push_log(f"✅ Tamamlandı. {len(_S['results'])} sinyal.",'ok')

def run_vol_scan(p):
    iv=get_interval(p.get('interval','1d')); hisseler=_libs['hisseler']
    thr=float(p.get('spike_thr',2.5)); min_s=int(p.get('min_score',75))
    tg_tok=p.get('tg_token',''); tg_cid=p.get('tg_chat_id','')
    _set('total',len(hisseler)); _set('progress',0)
    for i,h in enumerate(hisseler):
        if not _S['running']: break
        _set('progress',i+1); _set('stock',h)
        try:
            data=_fetch(h,iv)
            if data is None: continue
            hit=check_vol_spike(data,thr,min_s)
            if hit:
                hit['hisse']=h; _push_result(hit)
                _push_log(f"VOL SPIKE: {h} — Skor:{hit['skor']}",'ok')
                if tg_tok and tg_cid:
                    _send_tg(tg_tok,tg_cid,h,hit)
        except Exception: pass
    _set('completed',True); _set('running',False)
    _push_log(f"✅ Tamamlandı. {len(_S['results'])} sinyal.",'ok')

def _send_tg(tok,cid,h,hit):
    try:
        import requests as rq
        msg=(f"⚡ <b>VOLUME SPIKE!</b>\n📊 <b>{h}</b> | Skor:{hit['skor']}\n"
             f"💰 {hit['fiyat']:.4f} TL\n{hit['sinyal']}")
        rq.post(f"https://api.telegram.org/bot{tok}/sendMessage",
                json={'chat_id':cid,'text':msg,'parse_mode':'HTML'},timeout=5)
    except: pass

SCAN_MAP = {'vcp':run_vcp_scan,'dtk':run_dtk_scan,'rsi':run_rsi_scan,'vol':run_vol_scan}

# ════════════════════════════════════════════════════════════════════════════
#  FLASK ROUTES
# ════════════════════════════════════════════════════════════════════════════
@app.route('/')
def index(): return render_template('index.html')

@app.route('/api/init', methods=['POST'])
def api_init():
    if _S['initialized']:
        return jsonify({'status':'ready','count':len(_libs.get('hisseler',[]))})
    if not _S['running']:
        threading.Thread(target=init_libs, daemon=True).start()
    return jsonify({'status':'loading'})

@app.route('/api/status')
def api_status():
    return jsonify({'initialized':_S['initialized'],
                    'count':len(_libs.get('hisseler',[])),'error':_S['error']})

@app.route('/api/scan', methods=['POST'])
def api_scan():
    if not _S['initialized']:
        return jsonify({'error':'Sistem hazır değil.'}),400
    if _S['running']:
        return jsonify({'error':'Tarama devam ediyor.'}),400
    p = request.json or {}
    fn = SCAN_MAP.get(p.get('type','vcp'))
    if not fn: return jsonify({'error':'Geçersiz tip.'}),400
    with _lock:
        _S.update({'running':True,'completed':False,'results':[],
                   'logs':[],'error':None,'progress':0,'stock':''})
    threading.Thread(target=fn, args=(p,), daemon=True).start()
    return jsonify({'status':'ok'})

@app.route('/api/stop', methods=['POST'])
def api_stop():
    _set('running',False)
    return jsonify({'status':'ok'})

@app.route('/api/results')
def api_results():
    with _lock:
        r=sorted(_S['results'],key=lambda x:x.get('skor',0),reverse=True)
    return jsonify(r)

@app.route('/api/stream')
def api_stream():
    def gen():
        li=0
        while True:
            with _lock:
                snap={'running':_S['running'],'completed':_S['completed'],
                      'progress':_S['progress'],'total':_S['total'],
                      'stock':_S['stock'],'error':_S['error'],
                      'count':len(_S['results']),
                      'new_logs':_S['logs'][li:]}
                li=len(_S['logs'])
            yield f"data:{json.dumps(snap,ensure_ascii=False)}\n\n"
            time.sleep(0.35)
    return Response(stream_with_context(gen()),
                    mimetype='text/event-stream',
                    headers={'Cache-Control':'no-cache','X-Accel-Buffering':'no'})

if __name__=='__main__':
    port=int(os.environ.get('PORT',5000))
    print(f"▶ http://localhost:{port}")
    app.run(debug=False,threaded=True,host='0.0.0.0',port=port)
