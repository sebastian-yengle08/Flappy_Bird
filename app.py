"""App web (Flask) desplegable en Vercel: el agente Q-Learning juega Flappy Bird con la Q-Table entrenada.

Local:  pip install -r requirements.txt && flask --app app run
"""
import os

import numpy as np
from flask import Flask, jsonify, request, Response

from src.flappy.config import CONFIG
from src.flappy.env import FlappyBirdEnv
from src.flappy.discretizer import StateDiscretizer
from src.flappy.agent import QLearningAgent

app = Flask(__name__)
HERE = os.path.dirname(os.path.abspath(__file__))

_agent = QLearningAgent(CONFIG)
_agent.Q = np.load(os.path.join(HERE, "models", "qtable_flappy.npy"))
_agent.eps = 0.0
_disc = StateDiscretizer(CONFIG)


def _q(s):
    """Valores Q de (no hacer nada, saltar) en el estado s."""
    v = _agent.Q[s]
    return round(float(v[0]), 3), round(float(v[1]), 3)


def _rollout(agent, seed, max_steps, record=False):
    env = FlappyBirdEnv(max_steps=max_steps)
    s = _disc.discretize(env.reset(seed))
    snap = env.snapshot()
    frames = [[round(snap["y"], 1), [[p[0], p[1]] for p in snap["pipes"]], 0, 0, *_q(s)]] if record else None
    while True:
        q = _q(s) if record else None
        a = agent.select_action(s, greedy=True)
        obs, _, done, info = env.step(a)
        s = _disc.discretize(obs)
        if record:
            snap = env.snapshot()
            frames.append([round(snap["y"], 1), [[p[0], p[1]] for p in snap["pipes"]], snap["score"], a, *q])
        if done:
            return frames, info["score"], info["crashed"]


def _learn(seed: int, max_steps: int, episodes: int):
    """Aprendizaje en vivo: parte de la Q-Table entrenada y repite hasta `episodes` episodios de
    Q-Learning (ε = 0.1) sobre la misma semilla. Tras cada episodio se evalúa la política greedy en
    esa partida y se conserva el mejor checkpoint (misma idea que la validación del informe).
    Es sin estado: no modifica la Q-Table publicada."""
    ag = QLearningAgent(CONFIG, seed=seed)
    ag.Q = _agent.Q.copy()
    ag.eps = 0.1
    best_Q, best = ag.Q.copy(), _rollout(ag, seed, max_steps)[1]
    env = FlappyBirdEnv(max_steps=max_steps)
    for _ in range(episodes):
        s = _disc.discretize(env.reset(seed))
        while True:
            a = ag.select_action(s)
            obs, r, done, info = env.step(a)
            s2 = _disc.discretize(obs)
            ag.update(s, a, r, s2, info["crashed"])
            s = s2
            if done:
                break
        score, crashed = _rollout(ag, seed, max_steps)[1:]
        if score > best:
            best, best_Q = score, ag.Q.copy()
            if not crashed:
                break
    ag.Q = best_Q
    ag.eps = 0.0
    return ag


def play(seed: int, max_steps: int, learn: int = 0):
    """Un episodio con política greedy (ε = 0). Devuelve fotogramas compactos."""
    base_score = None
    agent = _agent
    if learn > 0:
        base_score = _rollout(_agent, seed, max_steps)[1]
        agent = _learn(seed, max_steps, learn)
    frames, score, crashed = _rollout(agent, seed, max_steps, record=True)
    return frames, score, crashed, base_score


@app.get("/api/play")
def api_play():
    seed = request.args.get("seed", 10000, type=int)
    max_steps = min(max(request.args.get("max_steps", 1500, type=int), 50), 3000)
    learn = min(max(request.args.get("learn", 0, type=int), 0), 1000)
    frames, score, crashed, base = play(seed, max_steps, learn)
    E = FlappyBirdEnv
    return jsonify(frames=frames, score=score, crashed=crashed, steps=len(frames) - 1, learn=learn, base_score=base,
                   env=dict(W=E.W, H=E.H, GROUND=E.GROUND, BIRD_X=E.BIRD_X, BIRD_R=E.BIRD_R,
                            PIPE_W=E.PIPE_W, GAP=E.GAP))


@app.get("/api/info")
def api_info():
    return jsonify({k: CONFIG[k] for k in ("alpha", "gamma", "eps0", "eps_min", "decay", "bins", "q_init", "dy_range")})


@app.get("/")
def index():
    return Response(PAGE, mimetype="text/html")


PAGE = """<!doctype html><html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Agente Q-Learning · Flappy Bird</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700&family=Newsreader:opsz,wght@6..72,400;6..72,600&display=swap" rel="stylesheet">
<style>
:root{--ink:#0e1a2b;--ink2:#1b2b44;--paper:#f4f6f9;--line:#d8dee8;--muted:#2b3a50;--line-strong:#aab7cb;--track:#e3e8f0;--bar:#9aa9c0;--tint:#e9eef5;--tint2:#e6f1f2;--stage-line:#2a3b57;--stage-edge:#3a4d6c;--r-lg:26px;--ease:cubic-bezier(.2,.7,.2,1);--dur-fast:120ms;--dur:220ms;--err-bg:#fbeceb;--err-ink:#7a1d17;--stage-bg:#0e1a2b;--field:#ffffff;--r-md:12px;--r-sm:10px;--r-xs:8px;--sea:#0b6e7a;--sea-d:#095763;--sun:#f2b01e;--ok:#1d6b34;--bad:#a3261e;
--display:'Bricolage Grotesque','Segoe UI',system-ui,sans-serif;--text:'Newsreader',Georgia,'Times New Roman',serif}
*{box-sizing:border-box}
html{-webkit-font-smoothing:antialiased;-moz-osx-font-smoothing:grayscale}
body{margin:0;background:var(--paper);color:var(--ink);font:17px/1.5 var(--text)}
.top{max-width:1120px;margin:0 auto;padding:28px 20px 8px;display:flex;justify-content:space-between;align-items:flex-end;gap:16px;flex-wrap:wrap}
.top h1{font:700 clamp(1.7rem,3.4vw,2.5rem)/1.05 var(--display);margin:0;letter-spacing:-.02em;text-wrap:balance}
.top p{margin:8px 0 0;color:var(--muted);max-width:46ch;text-wrap:pretty}
.top nav{display:flex;gap:18px;font:500 .95rem var(--display)}
.top nav a{color:var(--sea-d);text-decoration:none;border-bottom:1.5px solid currentColor;padding:6px 0}
.top nav a:hover{color:var(--ink)}
main{max-width:1120px;margin:0 auto;padding:20px 20px 56px;display:grid;grid-template-columns:minmax(0,340px) minmax(0,1fr);gap:40px;align-items:start}
@media(max-width:820px){main{grid-template-columns:minmax(0,1fr);gap:28px}.stage{position:static}}
.stage{position:sticky;top:16px;background:var(--stage-bg);border-radius:var(--r-lg);padding:14px 14px 16px;box-shadow:0 1px 2px rgba(14,26,43,.18),0 18px 40px -18px rgba(14,26,43,.5)}
.stage canvas{display:block;width:100%;max-width:312px;height:auto;margin:0 auto;border-radius:var(--r-md);outline:1px solid rgba(255,255,255,.12);outline-offset:-1px}
.prog{height:4px;background:var(--stage-line);border-radius:2px;margin:14px 2px 0;overflow:hidden}.prog i{display:block;height:100%;width:0;background:var(--sun)}
.tools{display:flex;gap:8px;justify-content:center;margin-top:12px}
.stage .ghost{background:transparent;color:#e8eef8;border:1px solid var(--stage-edge)}
.stage .ghost:hover{background:#1b2b44}
button{font:500 .95rem var(--display);padding:11px 16px;min-height:44px;border:0;border-radius:var(--r-sm);background:var(--sea);color:#fff;cursor:pointer;
 transition-property:transform,background-color,box-shadow;transition-duration:var(--dur-fast);transition-timing-function:var(--ease)}
button:hover{background:var(--sea-d)}button:active{transform:scale(.97)}button:disabled{opacity:.6;cursor:progress}
button.line{background:var(--field);color:var(--sea-d);box-shadow:inset 0 0 0 1.5px var(--sea)}button.line:hover{background:var(--tint2)}
:focus-visible{outline:3px solid var(--sun);outline-offset:2px}
section{padding:22px 0;border-top:2px solid var(--ink)}section:first-child{padding-top:18px;border-top:0}
h2{font:700 1.15rem/1.2 var(--display);margin:0 0 14px;letter-spacing:-.01em}
.nums{display:grid;grid-template-columns:repeat(3,1fr)}
.nums div{padding:0 16px;border-left:1px solid var(--line)}.nums div:first-child{padding-left:0;border-left:0}
.nums b{display:block;font:700 clamp(2rem,4vw,2.9rem)/1 var(--display);font-variant-numeric:tabular-nums;letter-spacing:-.02em}
.nums span{font-size:.92rem;color:var(--muted)}
#rs{font-size:1.5rem;padding-top:.5rem}#rs.ok{color:var(--ok)}#rs.bad{color:var(--bad)}
.cmp{margin:16px 0 0;padding:10px 14px;background:var(--field);border-radius:var(--r-sm);border-left:5px solid var(--sun);text-wrap:pretty}
.gauge{display:grid;grid-template-columns:150px minmax(0,1fr) 54px;gap:12px;align-items:center;margin:10px 0}
@media(max-width:480px){.gauge{grid-template-columns:104px minmax(0,1fr) 46px;font-size:.92rem}}
.track{height:18px;background:var(--track);border-radius:9px;overflow:hidden}
.track i{display:block;height:100%;width:0;background:var(--bar);border-radius:9px;transition-property:width,background-color;transition-duration:var(--dur-fast);transition-timing-function:var(--ease)}
.track i.win{background:var(--sun)}
.gauge b{font:600 1rem var(--display);font-variant-numeric:tabular-nums;text-align:right}
.why{margin:12px 0 0;color:var(--muted);text-wrap:pretty}
.rule{margin:14px 0 0;padding:10px 12px;background:var(--tint);border-radius:var(--r-xs);font:.85rem/1.5 ui-monospace,Menlo,Consolas,monospace;overflow:auto}
label{display:block;font:600 .95rem var(--display);margin:14px 0 5px}
label small{font:400 .88rem var(--text);color:var(--muted)}
input,select{width:100%;min-height:44px;padding:9px 12px;border:1px solid var(--line-strong);border-radius:var(--r-sm);background:var(--field);color:var(--ink);font:1rem var(--text)}
.row2{display:grid;grid-template-columns:1fr 1fr;gap:12px}
@media(max-width:480px){.row2{grid-template-columns:1fr}}
.hint{font-size:.9rem;color:var(--muted);margin:8px 0 0;text-wrap:pretty}
.btns{display:flex;gap:10px;margin-top:18px;flex-wrap:wrap}.btns button{flex:1 1 150px}
table{width:100%;border-collapse:collapse;font-size:.97rem}
th,td{padding:9px 6px;text-align:left;border-bottom:1px solid var(--line)}th{font:600 .92rem var(--display);color:var(--muted)}
td:last-child,th:last-child{text-align:right;font-variant-numeric:tabular-nums}
.foot{max-width:1120px;margin:0 auto;padding:0 20px 40px;color:var(--muted);font-size:.92rem}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--paper:#0b1220;--ink:#e8eef8;--muted:#b6c3d9;--line:#26354f;--line-strong:#3a4d6c;--track:#1b2a42;--bar:#5c6f90;--tint:#15223a;--tint2:#13303a;--sea:#2fa3b3;--sea-d:#7ccfda;--field:#101b2e;--err-bg:#3a1714;--err-ink:#ffb4ab}}
:root[data-theme="dark"]{--paper:#0b1220;--ink:#e8eef8;--muted:#b6c3d9;--line:#26354f;--line-strong:#3a4d6c;--track:#1b2a42;--bar:#5c6f90;--tint:#15223a;--tint2:#13303a;--sea:#2fa3b3;--sea-d:#7ccfda;--field:#101b2e;--err-bg:#3a1714;--err-ink:#ffb4ab}
@media(prefers-reduced-motion:reduce){*{transition-duration:0ms!important;animation:none!important}}
.sr{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap}
.err{margin:12px 0 0;padding:10px 12px;border-radius:var(--r-sm);background:var(--err-bg);color:var(--err-ink);display:flex;gap:10px;align-items:center;flex-wrap:wrap;font-size:.92rem}
.err button{min-height:40px;padding:8px 12px}
.err[hidden]{display:none}
details.more{margin-top:10px}details.more summary{cursor:pointer;color:var(--sea-d);font:500 .92rem var(--display)}
details.more p{margin:8px 0 0}
canvas:focus-visible{outline:3px solid var(--sun);outline-offset:3px}
</style></head><body>
<header class="top"><div><h1>Un agente que aprendió a jugar Flappy Bird</h1>
<p>Decide mirando una tabla de 7 200 valores Q. Elige una partida y observa qué valor gana en cada paso.</p></div>
<nav><a href="https://github.com/sebastian-yengle08/Flappy_Bird" target="_blank" rel="noopener">Código</a><a href="https://colab.research.google.com/drive/1pZurb6Atj5QT_7hb1Ha10muqQY7Yf_aH" target="_blank" rel="noopener">Cuaderno</a></nav></header>
<main>
<div class="stage"><canvas id="c" width="288" height="512" tabindex="0" role="img" aria-label="Partida de Flappy Bird jugada por el agente. Toca o pulsa espacio para pausar."></canvas>
<div class="prog" aria-hidden="true"><i id="pg"></i></div>
<div id="err" class="err" role="alert" hidden><span>No se pudo calcular la partida.</span><button id="retry" class="line">Reintentar</button></div>
<div class="tools"><button id="pp" class="ghost" title="Barra espaciadora">Pausa</button><button id="rp" class="ghost">Repetir</button></div></div>
<div>
<section><h2>Resultado de la partida</h2>
<p id="live" class="sr" role="status" aria-live="polite"></p>
<div class="nums"><div><b id="sc">–</b><span>Puntaje</span></div><div><b id="st">–</b><span>Pasos</span></div><div><b id="rs">–</b><span>Final</span></div></div>
<p class="cmp" id="cmp" style="display:none"></p></section>
<section><h2>Qué decide el agente</h2>
<p class="hint" style="margin:-6px 0 8px">Valor Q de cada acción en el paso actual. Gana la barra amarilla.</p>
<div class="gauge"><span>No hacer nada</span><div class="track"><i id="q0"></i></div><b id="v0">–</b></div>
<div class="gauge"><span>Saltar</span><div class="track"><i id="q1"></i></div><b id="v1">–</b></div>
<p class="why" id="act">Pulsa «Jugar partida» para empezar.</p>
<div class="rule">Q(s,a) ← Q(s,a) + α[r + γ·max Q(s',a') − Q(s,a)]<br>estado (dx, dy, vel) → 15×20×12 = 3 600 estados</div></section>
<section><h2>Configura la partida</h2>
<label for="seed">Semilla <small>(10000–10199 son las semillas de prueba del informe)</small></label>
<input id="seed" type="number" value="10000" min="0">
<div class="row2"><div><label for="ms">Límite de pasos</label><select id="ms"><option>500</option><option>1000</option><option selected>1500</option><option>3000</option></select></div>
<div><label for="sp">Velocidad</label><select id="sp"><option value="45">Lenta</option><option value="25" selected>Normal</option><option value="10">Rápida</option></select></div></div>
<label for="lr">Aprendizaje en vivo</label>
<select id="lr"><option value="0" selected>Ninguno: usa la Q-Table entrenada</option><option value="100">100 episodios</option><option value="500">500 episodios</option><option value="1000">1000 episodios</option></select>
<details class="more"><summary>¿Qué hace el aprendizaje en vivo?</summary><p class="hint" id="lnote">El agente repite la partida de esta semilla y corrige Q tras cada error. Conserva el mejor intento. La Q-Table publicada no cambia.</p></details>
<div class="btns"><button id="go">Jugar partida</button><button id="rnd" class="line">Semilla al azar</button></div></section>
<section><h2>Resultados del informe (semilla 42)</h2>
<table><tr><th>Métrica en 200 partidas de prueba</th><th>Valor</th></tr>
<tr><td>Puntaje medio</td><td>98.7</td></tr><tr><td>Puntaje máximo</td><td>221</td></tr>
<tr><td>Partidas completas sin chocar</td><td>11.5 %</td></tr><tr><td>Agente aleatorio</td><td>0.0</td></tr></table></section>
</div></main>
<p class="foot">Proyecto de IA Principios y Técnicas, UPAO (NRC 5028). El agente juega con política greedy (ε = 0).</p>
<script>
const $=id=>document.getElementById(id),cv=$('c'),g=cv.getContext('2d'),dpr=Math.min(window.devicePixelRatio||1,2);
const reduce=matchMedia('(prefers-reduced-motion: reduce)').matches;
cv.width=288*dpr;cv.height=512*dpr;g.scale(dpr,dpr);
let timer=null,D=null,k=0,paused=false,ovA=0;
const clouds=[[30,80,1],[170,140,.8],[250,50,.7],[90,200,.6]];
function cloud(x,y,s){g.fillStyle='rgba(255,255,255,.85)';[[0,0,16],[16,-6,20],[36,0,15],[18,6,18]].forEach(([dx,dy,r])=>{g.beginPath();g.arc(x+dx*s,y+dy*s,r*s,0,7);g.fill();});}
function city(E,off){g.fillStyle='#a9dbe3';for(let i=0;i<10;i++){const w=34,h=40+((i*37)%50),x=((i*w*1.1-off*.25)%(E.W+80)+E.W+80)%(E.W+80)-40;g.fillRect(x,E.GROUND-h,w,h);}}
function pipe(x,y,h,E,capY){const gr=g.createLinearGradient(x,0,x+E.PIPE_W,0);gr.addColorStop(0,'#4a8f25');gr.addColorStop(.45,'#7bc84a');gr.addColorStop(1,'#4a8f25');
g.fillStyle=gr;g.fillRect(x,y,E.PIPE_W,h);g.strokeStyle='#2f5d16';g.lineWidth=2;g.strokeRect(x,y,E.PIPE_W,h);
g.fillStyle=gr;g.fillRect(x-4,capY,E.PIPE_W+8,16);g.strokeRect(x-4,capY,E.PIPE_W+8,16);}
function bird(E,y,tilt,flap){g.save();g.translate(E.BIRD_X,y);g.rotate(tilt);
g.fillStyle='#f7d51d';g.strokeStyle='#000';g.lineWidth=1.5;g.beginPath();g.ellipse(0,0,E.BIRD_R+2,E.BIRD_R,0,0,7);g.fill();g.stroke();
g.fillStyle='#f6a21e';g.beginPath();g.ellipse(-4,3+(flap?-5:2),7,4,flap?-.5:.4,0,7);g.fill();g.stroke();
g.fillStyle='#fff';g.beginPath();g.arc(5,-4,4.2,0,7);g.fill();g.stroke();g.fillStyle='#000';g.beginPath();g.arc(6.4,-4,1.8,0,7);g.fill();
g.fillStyle='#f0602a';g.beginPath();g.moveTo(10,0);g.lineTo(18,2);g.lineTo(10,5);g.closePath();g.fill();g.stroke();g.restore();}
function draw(i){const E=D.env,f=D.frames[i],y=f[0],pipes=f[1],score=f[2],off=reduce?0:i*4;
const sky=g.createLinearGradient(0,0,0,E.GROUND);sky.addColorStop(0,'#4ec0ca');sky.addColorStop(1,'#cdeff3');g.fillStyle=sky;g.fillRect(0,0,E.W,E.GROUND);
clouds.forEach(([x,yy,s],n)=>cloud(((x-off*.15*s)%(E.W+80)+E.W+80)%(E.W+80)-40,yy,s));
city(E,off);
for(const[x,cy]of pipes){const t=cy-E.GAP/2,b=cy+E.GAP/2;pipe(x,0,t,E,t-16);pipe(x,b,E.GROUND-b,E,b);}
g.fillStyle='#ded895';g.fillRect(0,E.GROUND,E.W,E.H-E.GROUND);g.fillStyle='#8fcf4a';g.fillRect(0,E.GROUND,E.W,12);
g.fillStyle='#6aa83a';for(let x=-(off%24);x<E.W;x+=24){g.beginPath();g.moveTo(x,E.GROUND);g.lineTo(x+12,E.GROUND+12);g.lineTo(x+24,E.GROUND);g.fill();}
const prev=i?D.frames[i-1][0]:y,tilt=Math.max(-.5,Math.min(1.1,(y-prev)*.09));
bird(E,y,tilt,i&&f[3]===1);
g.fillStyle='#fff';g.strokeStyle='#000';g.lineWidth=4;g.lineJoin='round';g.font='bold 38px Georgia';g.textAlign='center';g.strokeText(score,E.W/2,64);g.fillText(score,E.W/2,64);
if(i===D.frames.length-1&&ovA>0){g.save();g.globalAlpha=ovA;g.fillStyle='rgba(14,26,43,.8)';g.fillRect(0,190,E.W,110);
g.fillStyle='#fff';g.textAlign='center';g.font='bold 22px Georgia';g.fillText(D.crashed?'Chocó':'Llegó al límite',E.W/2,226);
g.font='15px Georgia';g.fillText(D.steps+' pasos · puntaje '+D.score,E.W/2,256);g.restore();}}
function paintEmpty(){g.fillStyle='#cdeff3';g.fillRect(0,0,288,512);g.fillStyle='#0e1a2b';g.font='16px Georgia';g.textAlign='center';g.fillText('Cargando partida…',144,256);}
function panel(i){const f=D.frames[i],q0=f[4],q1=f[5],lo=Math.min(q0,q1,0),hi=Math.max(q0,q1,2.2);
const pc=v=>Math.max(4,(v-lo)/(hi-lo)*100)+'%';$('q0').style.width=pc(q0);$('q1').style.width=pc(q1);$('v0').textContent=q0.toFixed(2);$('v1').textContent=q1.toFixed(2);
$('q0').className=q0>=q1?'win':'';$('q1').className=q1>q0?'win':'';
$('act').textContent=i?('Paso '+i+': elige '+(f[3]?'saltar':'no hacer nada')+', la acción con mayor valor Q.'):'Inicio de la partida';
$('pg').style.width=(i/(D.frames.length-1)*100)+'%';}
function tick(){if(paused)return;draw(k);panel(k);if(++k>=D.frames.length){clearInterval(timer);k=D.frames.length-1;finish();}}
function finish(){const t0=performance.now();
 $('live').textContent='Partida terminada: '+D.score+' puntos en '+D.steps+' pasos. '+(D.crashed?'El agente chocó.':'Llegó al límite de pasos.');
 const step=t=>{ovA=reduce?1:Math.min(1,(t-t0)/220);draw(D.frames.length-1);if(ovA<1)requestAnimationFrame(step);};requestAnimationFrame(step);}
function start(){clearInterval(timer);k=0;paused=false;ovA=0;$('pp').textContent='Pausa';timer=setInterval(tick,+$('sp').value);}
function setBusy(b){$('go').disabled=b;$('go').textContent=b?'Calculando…':'Jugar partida';$('go').setAttribute('aria-busy',String(b));}
async function run(){clearInterval(timer);ovA=0;$('err').hidden=true;setBusy(true);
 try{const r=await fetch('/api/play?seed='+$('seed').value+'&max_steps='+$('ms').value+'&learn='+$('lr').value);if(!r.ok)throw new Error(r.status);D=await r.json();}
 catch(e){setBusy(false);$('err').hidden=false;$('live').textContent='No se pudo calcular la partida.';return;}
 setBusy(false);
 $('sc').textContent=D.score;$('st').textContent=D.steps;const rs=$('rs');rs.textContent=D.crashed?'Chocó':'Llegó al límite';rs.className=D.crashed?'bad':'ok';
 const cp=$('cmp');if(D.base_score!==null){cp.style.display='block';cp.textContent='Sin aprendizaje obtuvo '+D.base_score+' puntos. Con '+D.learn+' episodios de aprendizaje en vivo, '+D.score+'.';}else cp.style.display='none';
 start();}
function toggle(){if(!D)return;paused=!paused;$('pp').textContent=paused?'Seguir':'Pausa';}
$('go').onclick=run;$('retry').onclick=run;$('lr').onchange=run;$('rp').onclick=()=>D&&start();
$('sp').onchange=()=>{if(D&&!paused&&k<D.frames.length-1){clearInterval(timer);timer=setInterval(tick,+$('sp').value);}};
$('rnd').onclick=()=>{$('seed').value=Math.floor(Math.random()*90000);run();};
$('pp').onclick=toggle;cv.onclick=toggle;
addEventListener('keydown',e=>{if(e.code==='Space'&&!/INPUT|SELECT|BUTTON/.test(document.activeElement.tagName)){e.preventDefault();toggle();}});
paintEmpty();run();
</script></body></html>"""
