// node cpuprof.js FILE.cpuprofile : self time by function, and inclusive time of our own functions
const p = JSON.parse(require('fs').readFileSync(process.argv[2]));
const byId = new Map(p.nodes.map(n => [n.id, n])), self = new Map(), total = new Map(), parent = new Map();
for (const n of p.nodes) for (const c of n.children || []) parent.set(c, n.id);
const name = n => `${n.callFrame.functionName || '(anonymous)'} ${n.callFrame.url.split('/').slice(-2).join('/')}:${n.callFrame.lineNumber + 1}`;
let all = 0;
p.samples.forEach((id, i) => {
  const d = p.timeDeltas[i]; all += d;
  const n = byId.get(id); self.set(name(n), (self.get(name(n)) || 0) + d);
  const seen = new Set();
  for (let x = id; x !== undefined; x = parent.get(x)) { const k = name(byId.get(x)); if (!seen.has(k)) { seen.add(k); total.set(k, (total.get(k) || 0) + d); } }
});
const top = (m, k) => [...m].sort((a, b) => b[1] - a[1]).slice(0, k).map(([n, d]) => `${(100 * d / all).toFixed(1).padStart(6)}%  ${n}`).join('\n');
console.log('self\n' + top(self, 28) + '\n\ninclusive\n' + top(total, 45));
