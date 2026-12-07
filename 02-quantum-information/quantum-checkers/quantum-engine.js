// =====================================================
// quantum-engine.js — Quantum Checkers Engine
// =====================================================

// --- Complex helpers ---
function cMul(a, b) { return [a[0]*b[0]-a[1]*b[1], a[0]*b[1]+a[1]*b[0]]; }
function cAdd(a, b) { return [a[0]+b[0], a[1]+b[1]]; }
function cConj(a) { return [a[0], -a[1]]; }
function cAbs2(a) { return a[0]*a[0] + a[1]*a[1]; }

const S = 1/Math.sqrt(2);
const C0=[0,0], C1=[1,0], Cm1=[-1,0], Ci=[0,1], Cmi=[0,-1], Cs=[S,0], Cms=[-S,0];

const Gates = {
  CNOT_ctrl1: [[C1,C0,C0,C0],[C0,C1,C0,C0],[C0,C0,C0,C1],[C0,C0,C1,C0]],
  CNOT_ctrl2: [[C1,C0,C0,C0],[C0,C0,C0,C1],[C0,C0,C1,C0],[C0,C1,C0,C0]],
  H_q1: [[Cs,Cs,C0,C0],[Cs,Cms,C0,C0],[C0,C0,Cs,Cs],[C0,C0,Cs,Cms]],
  H_q2: [[Cs,C0,Cs,C0],[C0,Cs,C0,Cs],[Cs,C0,Cms,C0],[C0,Cs,C0,Cms]],
  X_q2: [[C0,C1,C0,C0],[C1,C0,C0,C0],[C0,C0,C0,C1],[C0,C0,C1,C0]],
  Y_q2: [[C0,Cmi,C0,C0],[Ci,C0,C0,C0],[C0,C0,C0,Cmi],[C0,C0,Ci,C0]],
  Z_q2: [[C1,C0,C0,C0],[C0,Cm1,C0,C0],[C0,C0,C1,C0],[C0,C0,C0,Cm1]]
};

function applyGate4(g, s) {
  const o = [[0,0],[0,0],[0,0],[0,0]];
  for (let i=0;i<4;i++) for (let j=0;j<4;j++) o[i]=cAdd(o[i],cMul(g[i][j],s[j]));
  return o;
}

function normSpin(s) {
  let n=0; for(let i=0;i<4;i++) n+=cAbs2(s[i]);
  n=Math.sqrt(n); if(n<1e-15) return s;
  return s.map(c=>[c[0]/n,c[1]/n]);
}

function idxToXY(idx) { return [(idx%5)-2, Math.floor(idx/5)-2]; }
function xyToIdx(x,y) { return ((((y+2)%5)+5)%5)*5 + ((((x+2)%5)+5)%5); }

const NBR = [];
for (let i=0;i<25;i++) {
  const [x,y]=idxToXY(i);
  NBR.push([xyToIdx(x,y-1),xyToIdx(x,y+1),xyToIdx(x-1,y),xyToIdx(x+1,y)]);
}

// --- QuantumState ---
class QuantumState {
  constructor() {
    this.psi = new Float64Array(1250);
    this.psi[(12*25+12)*2] = 1;
    this.spin = [[0,0],[S,0],[-S,0],[0,0]];
  }

  _propOnce() {
    const np = new Float64Array(1250);
    for (let i1=0;i1<25;i1++) {
      const n1=NBR[i1];
      for (let i2=0;i2<25;i2++) {
        const k=(i1*25+i2)*2;
        const re=this.psi[k], im=this.psi[k+1];
        if (re===0 && im===0) continue;
        for (let a=0;a<4;a++) {
          const n2=NBR[i2];
          for (let b=0;b<4;b++) {
            const t=(n1[a]*25+n2[b])*2;
            np[t]   += re*0.25;
            np[t+1] += im*0.25;
          }
        }
      }
    }
    this.psi = np;
    let nm=0;
    for (let i=0;i<1250;i+=2) nm += this.psi[i]*this.psi[i]+this.psi[i+1]*this.psi[i+1];
    nm=Math.sqrt(nm); if(nm>1e-15) for(let i=0;i<1250;i++) this.psi[i]/=nm;
  }

  step() {
    this._propOnce(); this._propOnce();

    const pr=new Float64Array(625);
    let tot=0;
    for (let i=0;i<625;i++) { pr[i]=this.psi[i*2]*this.psi[i*2]+this.psi[i*2+1]*this.psi[i*2+1]; tot+=pr[i]; }
    let r=Math.random()*tot, ch=0;
    for (let i=0;i<625;i++) { r-=pr[i]; if(r<=0){ch=i;break;} }
    const i1=Math.floor(ch/25), i2=ch%25;
    const [x1,y1]=idxToXY(i1), [x2,y2]=idxToXY(i2);

    this.psi=new Float64Array(1250);
    this.psi[(i1*25+i2)*2]=1;

    const xm=x1===x2, ym=y1===y2;
    let type, gate='', control=-1;

    if ((xm&&!ym)||(!xm&&ym)) {
      type='A';
      if (xm) { control = y1>y2?0 : y2>y1?1 : 0; }
      else    { control = x1>x2?0 : x2>x1?1 : 0; }
      if (control===0) { this.spin=applyGate4(Gates.CNOT_ctrl1,this.spin); gate='CNOT_ctrl1'; }
      else             { this.spin=applyGate4(Gates.CNOT_ctrl2,this.spin); gate='CNOT_ctrl2'; }
      this.spin=normSpin(this.spin);
    } else {
      type='B';
      if (Math.random()<0.5) { this.spin=applyGate4(Gates.H_q1,this.spin); gate='H_q1'; }
      else                   { this.spin=applyGate4(Gates.H_q2,this.spin); gate='H_q2'; }
      this.spin=normSpin(this.spin);
    }

    return { type, p1:[x1,y1], p2:[x2,y2], gate, control,
             bloch1:this.getBloch1(), bloch2:this.getBloch2() };
  }

  getRho2() {
    const s=this.spin;
    const r00=cAbs2(s[0])+cAbs2(s[2]);
    const r11=cAbs2(s[1])+cAbs2(s[3]);
    const r01=cAdd(cMul(s[0],cConj(s[1])),cMul(s[2],cConj(s[3])));
    return [[[r00,0],r01],[cConj(r01),[r11,0]]];
  }

  getRho1() {
    const s=this.spin;
    const r00=cAbs2(s[0])+cAbs2(s[1]);
    const r11=cAbs2(s[2])+cAbs2(s[3]);
    const r01=cAdd(cMul(s[0],cConj(s[2])),cMul(s[1],cConj(s[3])));
    return [[[r00,0],r01],[cConj(r01),[r11,0]]];
  }

  getBloch2() {
    const rho=this.getRho2();
    return [2*rho[0][1][0], -2*rho[0][1][1], rho[0][0][0]-rho[1][1][0]];
  }

  getBloch1() {
    const rho=this.getRho1();
    return [2*rho[0][1][0], -2*rho[0][1][1], rho[0][0][0]-rho[1][1][0]];
  }

  getRz2() {
    const s=this.spin;
    return (cAbs2(s[0])+cAbs2(s[2]))-(cAbs2(s[1])+cAbs2(s[3]));
  }

  measurePauli(p) {
    const rho=this.getRho2();
    let expect, gate;
    if (p==='X') { expect=2*rho[0][1][0]; gate=Gates.X_q2; }
    else if (p==='Y') { expect=-2*rho[0][1][1]; gate=Gates.Y_q2; }
    else { expect=rho[0][0][0]-rho[1][1][0]; gate=Gates.Z_q2; }

    const probPlus=Math.min(1,Math.max(0,(1+expect)/2));
    const outcome=Math.random()<probPlus?1:-1;

    // Collapse spin to eigenstate: project onto +1 or -1 eigenspace of the Pauli on Q2
    // For Pauli P on Q2, eigenstate projectors act on q2 subspace.
    // +1 eigenstate projector: (I + P)/2,  -1: (I - P)/2
    // Apply projector (I_{q1} ⊗ proj_{q2}) to spin, then renormalize.
    const s = this.spin;
    const ns = [[0,0],[0,0],[0,0],[0,0]];

    if (p === 'Z') {
      // Z eigenstates: |u⟩ (+1), |d⟩ (-1)
      if (outcome === 1) {
        // keep q2=u components: indices 0(uu),2(du)
        ns[0] = [...s[0]]; ns[2] = [...s[2]];
      } else {
        // keep q2=d components: indices 1(ud),3(dd)
        ns[1] = [...s[1]]; ns[3] = [...s[3]];
      }
    } else if (p === 'X') {
      // X eigenstates: |+⟩=(|u⟩+|d⟩)/√2 (+1), |−⟩=(|u⟩−|d⟩)/√2 (-1)
      // Project: for each q1 block, project q2 onto |+⟩ or |−⟩
      // q1=u block: s[0](q2=u), s[1](q2=d)
      // q1=d block: s[2](q2=u), s[3](q2=d)
      if (outcome === 1) {
        // coeff onto |+⟩ = (s_u + s_d)/√2, then |+⟩ = (|u⟩+|d⟩)/√2
        // result_u = (s_u + s_d)/2, result_d = (s_u + s_d)/2
        const a0 = cAdd(s[0], s[1]); // (s[0]+s[1])
        const a1 = cAdd(s[2], s[3]);
        ns[0] = [a0[0]*0.5, a0[1]*0.5]; ns[1] = [a0[0]*0.5, a0[1]*0.5];
        ns[2] = [a1[0]*0.5, a1[1]*0.5]; ns[3] = [a1[0]*0.5, a1[1]*0.5];
      } else {
        const a0 = [s[0][0]-s[1][0], s[0][1]-s[1][1]];
        const a1 = [s[2][0]-s[3][0], s[2][1]-s[3][1]];
        ns[0] = [a0[0]*0.5, a0[1]*0.5]; ns[1] = [-a0[0]*0.5, -a0[1]*0.5];
        ns[2] = [a1[0]*0.5, a1[1]*0.5]; ns[3] = [-a1[0]*0.5, -a1[1]*0.5];
      }
    } else { // Y
      // Y eigenstates: |+i⟩=(|u⟩+i|d⟩)/√2 (+1), |−i⟩=(|u⟩−i|d⟩)/√2 (-1)
      if (outcome === 1) {
        // coeff = (s_u − i·s_d)/√2, result: |u⟩ comp = coeff/√2, |d⟩ comp = i·coeff/√2
        // result_u = (s_u − i·s_d)/2, result_d = i·(s_u − i·s_d)/2 = (i·s_u + s_d)/2
        // q1=u block
        const cu = [s[0][0]-cMul(Cmi,s[1])[0], s[0][1]-cMul(Cmi,s[1])[1]]; // s[0] - (-i)*s[1] = s[0]+i*s[1]
        // Actually: coeff onto |+i⟩ = ⟨+i|ψ_q2⟩ = (⟨u|−i⟨d|)(s_u|u⟩+s_d|d⟩)/√2 = (s_u − i·s_d)/√2
        // Then project: coeff * |+i⟩ = coeff*(|u⟩+i|d⟩)/√2
        // result_u = coeff/√2 = (s_u − i·s_d)/2
        // result_d = i·coeff/√2 = i·(s_u − i·s_d)/2 = (i·s_u + s_d)/2
        const su0=s[0], sd0=s[1], su1=s[2], sd1=s[3];
        // (s_u - i*s_d)/2 for q1=u
        const t0 = [su0[0]-cMul(Ci,sd0)[0], su0[1]-cMul(Ci,sd0)[1]];
        ns[0] = [t0[0]*0.5, t0[1]*0.5];
        // i*(s_u - i*s_d)/2 = (i*s_u + s_d)/2
        const it0 = cMul(Ci, t0);
        ns[1] = [it0[0]*0.5, it0[1]*0.5];
        // same for q1=d
        const t1 = [su1[0]-cMul(Ci,sd1)[0], su1[1]-cMul(Ci,sd1)[1]];
        ns[2] = [t1[0]*0.5, t1[1]*0.5];
        const it1 = cMul(Ci, t1);
        ns[3] = [it1[0]*0.5, it1[1]*0.5];
      } else {
        // |−i⟩ = (|u⟩−i|d⟩)/√2, coeff = (s_u + i·s_d)/√2
        // result_u = (s_u + i·s_d)/2
        // result_d = −i·(s_u + i·s_d)/2 = (−i·s_u + s_d)/2
        const su0=s[0], sd0=s[1], su1=s[2], sd1=s[3];
        const t0 = cAdd(su0, cMul(Ci,sd0));
        ns[0] = [t0[0]*0.5, t0[1]*0.5];
        const mit0 = cMul(Cmi, t0);
        ns[1] = [mit0[0]*0.5, mit0[1]*0.5];
        const t1 = cAdd(su1, cMul(Ci,sd1));
        ns[2] = [t1[0]*0.5, t1[1]*0.5];
        const mit1 = cMul(Cmi, t1);
        ns[3] = [mit1[0]*0.5, mit1[1]*0.5];
      }
    }

    this.spin = normSpin(ns);
    return outcome;
  }

  getMarginal1() {
    const m=new Float64Array(25);
    for (let i1=0;i1<25;i1++) for (let i2=0;i2<25;i2++) {
      const k=(i1*25+i2)*2; m[i1]+=this.psi[k]*this.psi[k]+this.psi[k+1]*this.psi[k+1];
    }
    return m;
  }

  getMarginal2() {
    const m=new Float64Array(25);
    for (let i1=0;i1<25;i1++) for (let i2=0;i2<25;i2++) {
      const k=(i1*25+i2)*2; m[i2]+=this.psi[k]*this.psi[k]+this.psi[k+1]*this.psi[k+1];
    }
    return m;
  }
}

// --- Strategies ---

class RandomStrategy {
  constructor() { this.name='Random'; this.actionCount=0; }
  act() {
    this.actionCount++;
    return ['Pass','X','Y','Z'][Math.floor(Math.random()*4)];
  }
}

class AlwaysZStrategy {
  constructor() { this.name='Always-Z'; this.actionCount=0; }
  act() { this.actionCount++; return 'Z'; }
}

class GreedyStrategy {
  constructor() { this.name='Greedy'; this.actionCount=0; }
  act(rho2, bloch2) {
    this.actionCount++;
    const [rx,ry,rz]=bloch2;
    const ax=Math.abs(rx), ay=Math.abs(ry), az=Math.abs(rz);
    const mx=Math.max(ax,ay,az);
    if (mx>0.3) {
      if (ax===mx) return 'X';
      if (ay===mx) return 'Y';
      return 'Z';
    }
    return 'Pass';
  }
}

class MABStrategy {
  constructor() {
    this.name='MAB'; this.actionCount=0;
    this.gamma=0.9;
    this.arms=['Pass','X','Y','Z'];
    this.discSum=[0,0,0,0];
    this.discCount=[0,0,0,0];
    this.armCounts=[0,0,0,0];
    this.caseANum=0;
  }
  act() {
    this.actionCount++;
    this.caseANum++;
    if (this.caseANum<=4) {
      const idx=this.caseANum-1;
      this.armCounts[idx]++;
      return this.arms[idx];
    }
    let totalDisc=0;
    for (let i=0;i<4;i++) totalDisc+=this.discCount[i];
    let best=0, bestV=-Infinity;
    for (let i=0;i<4;i++) {
      const avg=this.discCount[i]>1e-10?this.discSum[i]/this.discCount[i]:0;
      const ucb=avg+0.5*Math.sqrt(Math.log(totalDisc+1)/(this.discCount[i]+1e-6));
      if (ucb>bestV) { bestV=ucb; best=i; }
    }
    this.armCounts[best]++;
    return this.arms[best];
  }
  update(armName, outcome) {
    const idx=this.arms.indexOf(armName);
    if (idx>=0) {
      this.discSum[idx]+=outcome;
      this.discCount[idx]+=1;
    }
    for (let i=0;i<4;i++) {
      this.discSum[i]*=this.gamma;
      this.discCount[i]*=this.gamma;
    }
  }
}

// --- StrategyRunner ---
class StrategyRunner {
  constructor(targetT) {
    this.targetT = targetT;
    this.caseACount = 0;
    this.stepNum = 0;
    this.done = false;

    this.states = [new QuantumState(), new QuantumState(), new QuantumState(), new QuantumState()];
    this.strategies = [new RandomStrategy(), new AlwaysZStrategy(), new GreedyStrategy(), new MABStrategy()];
    this.scores = [0,0,0,0];
    this.scoreHistory = [[],[],[],[]];
  }

  stepAll() {
    if (this.done) return null;
    this.stepNum++;

    const events = [];
    for (let i=0;i<4;i++) events.push(this.states[i].step());

    // Use first state's event for display purposes (type may differ across states)
    const actions=['','','',''];
    const outcomes=[0,0,0,0];
    const eventTypes = events.map(e=>e.type);

    for (let i=0;i<4;i++) {
      if (events[i].type==='A') {
        const rho2=this.states[i].getRho2();
        const bloch2=this.states[i].getBloch2();
        const action=this.strategies[i].act(rho2, bloch2);
        actions[i]=action;
        if (action!=='Pass') {
          const out=this.states[i].measurePauli(action);
          outcomes[i]=out;
          this.scores[i]+=out;
        }
        if (i===3) this.strategies[3].update(action, outcomes[3]);
      }
    }

    // Track Case A count using first state for progress display
    // But each state independently counts — use max for done check
    let anyCaseA = false;
    for (let i=0;i<4;i++) if (events[i].type==='A') anyCaseA=true;

    if (anyCaseA) {
      this.caseACount++;
      for (let i=0;i<4;i++) this.scoreHistory[i].push(this.scores[i]);
    }

    if (this.caseACount>=this.targetT) this.done=true;

    return {
      step: this.stepNum,
      eventTypes,
      events,
      actions, outcomes,
      caseACount: this.caseACount,
      scores: [...this.scores],
      done: this.done
    };
  }

  getResults() {
    const n=this.caseACount||1;
    return {
      scores: [...this.scores],
      avgScores: this.scores.map(s=>s/n),
      scoreHistory: this.scoreHistory.map(h=>[...h]),
      mabArmCounts: [...this.strategies[3].armCounts],
      actionCounts: this.strategies.map(s=>s.actionCount)
    };
  }
}
