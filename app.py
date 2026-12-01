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
<style>
:root{--navy:#1f3864;--ink:#111;--line:#d5ddec;--bg:#eef2f9;--card:#fff;--ok:#2e7d32;--bad:#b3261e}
*{box-sizing:border-box}
body{font-family:Georgia,'Times New Roman',serif;background:var(--bg);color:var(--ink);margin:0}
header{background:linear-gradient(135deg,#1f3864,#2f5597);color:#fff;padding:24px 16px}
header>div{max-width:1000px;margin:0 auto;display:flex;align-items:center;gap:14px;flex-wrap:wrap}
header h1{margin:0;font-size:1.65rem}header p{margin:4px 0 0;color:#dbe5f7;font-size:.93rem}
.logo{width:46px;height:46px;border-radius:50%;background:#f7d51d;border:3px solid #fff;flex:none;position:relative}
.logo:after{content:"";position:absolute;right:8px;top:12px;width:9px;height:9px;background:#fff;border-radius:50%;box-shadow:2px 0 0 -3px #000}
main{max-width:1000px;margin:0 auto;padding:22px 16px 30px;display:grid;grid-template-columns:330px 1fr;gap:22px;align-items:start}
@media(max-width:780px){main{grid-template-columns:minmax(0,1fr)}}
.card{min-width:0}main>div{min-width:0}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px;box-shadow:0 2px 6px rgba(31,56,100,.08)}
.card+.card{margin-top:18px}
.card h2{font-size:.95rem;margin:0 0 12px;color:var(--navy);border-bottom:2px solid var(--navy);padding-bottom:6px;text-transform:uppercase;letter-spacing:.6px}
.stage{position:relative;width:288px;max-width:100%;margin:0 auto}
canvas{display:block;border:2px solid var(--navy);border-radius:8px;width:288px;max-width:100%;height:auto;touch-action:manipulation}
.bar{height:6px;background:#dbe3f2;border-radius:3px;margin:10px auto 0;width:288px;max-width:100%;overflow:hidden}.bar i{display:block;height:100%;width:0;background:var(--navy)}
.tools{display:flex;gap:8px;justify-content:center;margin-top:10px}
.m{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-bottom:6px}
.m div{background:var(--bg);border:1px solid var(--line);border-radius:8px;padding:10px;text-align:center}
.m small{display:block;color:#222;font-size:.76rem}.m b{font-size:1.55rem;color:var(--navy)}
label{display:block;font-size:.86rem;margin:12px 0 4px;font-weight:bold}
input,select{padding:8px;border:1px solid #9db0cf;border-radius:6px;width:100%;font:inherit;background:#fff}
button{padding:9px 14px;background:var(--navy);color:#fff;border:0;border-radius:6px;cursor:pointer;font:inherit}
button:hover{background:#2f5597}button:disabled{opacity:.6;cursor:wait}
button.alt{background:#fff;color:var(--navy);border:1px solid var(--navy)}button.alt:hover{background:#e8eefa}
.btns{display:flex;gap:8px;margin-top:14px}.btns button{flex:1}
.qrow{display:grid;grid-template-columns:96px 1fr 52px;gap:8px;align-items:center;font-size:.86rem;margin:8px 0}
.qb{height:14px;background:#e6ebf5;border-radius:7px;overflow:hidden}.qb i{display:block;height:100%;width:0;background:#9db0cf;transition:width .08s}
.qb i.win{background:var(--navy)}
.note{font-size:.8rem;color:#222;margin:8px 0 0}
.dec{margin:12px 0 0;padding:8px 10px;background:var(--bg);border-left:4px solid var(--navy);border-radius:4px;font-size:.9rem}
table{width:100%;border-collapse:collapse;font-size:.88rem}
td,th{padding:6px 8px;border-bottom:1px solid var(--line);text-align:left}th{background:#d9e2f3}
pre{background:var(--bg);padding:10px;border-radius:6px;font-size:.78rem;overflow:auto;margin:12px 0 0}
small.h{color:#222;font-weight:normal}
footer{text-align:center;font-size:.85rem;padding:0 16px 30px}footer a{color:var(--navy)}
#rs.ok{color:var(--ok)}#rs.bad{color:var(--bad)}
</style></head><body>
<header><div><span class="logo"></span><div><h1>Agente Q-Learning para Flappy Bird</h1>
<p>IA Principios y Técnicas · UPAO (NRC 5028) — política greedy (ε = 0) sobre la Q-Table entrenada</p></div></div></header>
<main>
<section class="card"><h2>Partida</h2>
<div class="stage"><canvas id="c" width="288" height="512"></canvas></div>
<div class="bar"><i id="pg"></i></div>
<div class="tools"><button id="pp" class="alt" title="Espacio">⏯ Pausa</button><button id="rp" class="alt">↺ Repetir</button></div>
</section>
<div>
<section class="card"><h2>Resultado</h2>
<div class="m"><div><small>Puntaje</small><b id="sc">–</b></div><div><small>Pasos</small><b id="st">–</b></div><div><small>Final</small><b id="rs" style="font-size:1.05rem">–</b></div></div>
<p class="dec" id="cmp" style="display:none"></p>
</section>
<section class="card"><h2>Decisión del agente</h2>
<div class="qrow"><span>Q(no hacer nada)</span><div class="qb"><i id="q0"></i></div><b id="v0">–</b></div>
<div class="qrow"><span>Q(saltar)</span><div class="qb"><i id="q1"></i></div><b id="v1">–</b></div>
<p class="dec" id="act">Pulsa «Jugar episodio» para comenzar.</p>
<pre>Q(s,a) ← Q(s,a) + α[r + γ·max Q(s',a') − Q(s,a)]
estado (dx, dy, vel) → 15×20×12 = 3 600 estados</pre>
</section>
<section class="card"><h2>Episodio</h2>
<label for="seed">Semilla del entorno <small class="h">(10000–10199: semillas de prueba del informe)</small></label>
<input id="seed" type="number" value="10000" min="0">
<label for="ms">Límite de pasos</label>
<select id="ms"><option>500</option><option>1000</option><option selected>1500</option><option>3000</option></select>
<label for="lr">Aprendizaje en vivo <small class="h">(reentrena sobre esta misma partida)</small></label>
<select id="lr"><option value="0" selected>Ninguno (Q-Table entrenada)</option><option value="100">100 episodios</option><option value="500">500 episodios</option><option value="1000">1000 episodios</option></select>
<p class="note" id="lnote">Con «Ninguno» el agente usa la Q-Table congelada del informe. Con aprendizaje en vivo parte de esa tabla, repite la partida de esta semilla actualizando Q tras cada error y conserva el mejor intento; la Q-Table publicada no cambia.</p>
<label for="sp">Velocidad</label>
<select id="sp"><option value="45">Lenta</option><option value="25" selected>Normal</option><option value="10">Rápida</option></select>
<div class="btns"><button id="go">Jugar episodio</button><button id="rnd" class="alt">Semilla al azar</button></div>
</section>
<section class="card"><h2>Resultados del informe (semilla 42)</h2>
<table><tr><th>Métrica (200 ep. de prueba)</th><th>Valor</th></tr>
<tr><td>Puntaje medio</td><td>98.7</td></tr><tr><td>Puntaje máximo</td><td>221</td></tr>
<tr><td>Supervivencia</td><td>11.5 %</td></tr><tr><td>Agente aleatorio</td><td>0.0</td></tr></table>
</section>
</div></main>
<footer><a href="https://github.com/sebastian-yengle08/Flappy_Bird" target="_blank" rel="noopener">Código en GitHub</a> ·
<a href="https://colab.research.google.com/drive/1pZurb6Atj5QT_7hb1Ha10muqQY7Yf_aH" target="_blank" rel="noopener">Cuaderno de Colab</a></footer>
<script>
const $=id=>document.getElementById(id),cv=$('c'),g=cv.getContext('2d'),dpr=Math.min(window.devicePixelRatio||1,2);
cv.width=288*dpr;cv.height=512*dpr;g.scale(dpr,dpr);
let timer=null,D=null,k=0,paused=false;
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
function draw(i){const E=D.env,f=D.frames[i],y=f[0],pipes=f[1],score=f[2],off=i*4;
const sky=g.createLinearGradient(0,0,0,E.GROUND);sky.addColorStop(0,'#4ec0ca');sky.addColorStop(1,'#cdeff3');g.fillStyle=sky;g.fillRect(0,0,E.W,E.GROUND);
clouds.forEach(([x,yy,s],n)=>cloud(((x-off*.15*s)%(E.W+80)+E.W+80)%(E.W+80)-40,yy,s));
city(E,off);
for(const[x,cy]of pipes){const t=cy-E.GAP/2,b=cy+E.GAP/2;pipe(x,0,t,E,t-16);pipe(x,b,E.GROUND-b,E,b);}
g.fillStyle='#ded895';g.fillRect(0,E.GROUND,E.W,E.H-E.GROUND);g.fillStyle='#8fcf4a';g.fillRect(0,E.GROUND,E.W,12);
g.fillStyle='#6aa83a';for(let x=-(off%24);x<E.W;x+=24){g.beginPath();g.moveTo(x,E.GROUND);g.lineTo(x+12,E.GROUND+12);g.lineTo(x+24,E.GROUND);g.fill();}
const prev=i?D.frames[i-1][0]:y,tilt=Math.max(-.5,Math.min(1.1,(y-prev)*.09));
bird(E,y,tilt,i&&f[3]===1);
g.fillStyle='#fff';g.strokeStyle='#000';g.lineWidth=4;g.lineJoin='round';g.font='bold 38px Georgia';g.textAlign='center';g.strokeText(score,E.W/2,64);g.fillText(score,E.W/2,64);
if(i===D.frames.length-1){g.fillStyle='rgba(0,0,0,.45)';g.fillRect(0,200,E.W,90);g.fillStyle='#fff';g.font='bold 24px Georgia';g.lineWidth=0;g.fillText(D.crashed?'Choque':'Límite de pasos',E.W/2,238);g.font='16px Georgia';g.fillText('Puntaje: '+D.score,E.W/2,266);}}
function panel(i){const f=D.frames[i],q0=f[4],q1=f[5],lo=Math.min(q0,q1,0),hi=Math.max(q0,q1,2.2);
const pc=v=>Math.max(4,(v-lo)/(hi-lo)*100)+'%';$('q0').style.width=pc(q0);$('q1').style.width=pc(q1);$('v0').textContent=q0.toFixed(2);$('v1').textContent=q1.toFixed(2);
$('q0').className=q0>=q1?'win':'';$('q1').className=q1>q0?'win':'';
$('act').textContent=i?('Paso '+i+' → '+(f[3]?'🔼 saltar':'⏬ no hacer nada')+' (elige el mayor valor Q)'):'Inicio del episodio';
$('pg').style.width=(i/(D.frames.length-1)*100)+'%';}
function tick(){if(paused)return;draw(k);panel(k);if(++k>=D.frames.length){clearInterval(timer);k=D.frames.length-1;}}
function start(){clearInterval(timer);k=0;paused=false;$('pp').textContent='⏯ Pausa';timer=setInterval(tick,+$('sp').value);}
async function run(){clearInterval(timer);$('go').disabled=true;
const r=await fetch('/api/play?seed='+$('seed').value+'&max_steps='+$('ms').value+'&learn='+$('lr').value);D=await r.json();$('go').disabled=false;
$('sc').textContent=D.score;$('st').textContent=D.steps;const rs=$('rs');rs.textContent=D.crashed?'Choque':'Límite';rs.className=D.crashed?'bad':'ok';const cp=$('cmp');if(D.base_score!==null){cp.style.display='block';cp.textContent='Sin aprendizaje: '+D.base_score+' puntos → con '+D.learn+' episodios de aprendizaje en vivo: '+D.score+' puntos.';}else cp.style.display='none';start();}
$('go').onclick=run;$('lr').onchange=run;$('rp').onclick=()=>D&&start();$('sp').onchange=()=>D&&!paused&&k<D.frames.length-1&&(clearInterval(timer),timer=setInterval(tick,+$('sp').value));
$('rnd').onclick=()=>{$('seed').value=Math.floor(Math.random()*90000);run();};
function toggle(){if(!D)return;paused=!paused;$('pp').textContent=paused?'▶ Seguir':'⏯ Pausa';}
$('pp').onclick=toggle;addEventListener('keydown',e=>{if(e.code==='Space'&&!/INPUT|SELECT/.test(document.activeElement.tagName)){e.preventDefault();toggle();}});
run();
</script></body></html>"""
