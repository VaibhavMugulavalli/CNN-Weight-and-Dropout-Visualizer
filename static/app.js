// Utility: draw heatmap with per-tensor min/max blue->red
function drawHeatmap(canvas, values, w, h) {
	const ctx = canvas.getContext('2d');
	const data = values;
	let min = Infinity, max = -Infinity;
	for (let i = 0; i < data.length; i++) { const v = data[i]; if (v < min) min = v; if (v > max) max = v; }
	const img = ctx.createImageData(w, h);
	for (let i = 0; i < w * h; i++) {
		const v = data[i] ?? 0;
		const t = (v - min) / (max - min || 1);
		const r = Math.round(255 * t);
		const b = Math.round(255 * (1 - t));
		const idx = i * 4;
		img.data[idx + 0] = r;
		img.data[idx + 1] = 0;
		img.data[idx + 2] = b;
		img.data[idx + 3] = 255;
	}
	ctx.putImageData(img, 0, 0);
}

// Utility: draw mask (0/1) black/white
function drawMask(canvas, mask, w, h) {
	const ctx = canvas.getContext('2d');
	const img = ctx.createImageData(w, h);
	for (let i = 0; i < w * h; i++) {
		const v = mask[i] ? 255 : 0;
		const idx = i * 4;
		img.data[idx + 0] = v;
		img.data[idx + 1] = v;
		img.data[idx + 2] = v;
		img.data[idx + 3] = 255;
	}
	ctx.putImageData(img, 0, 0);
}

// Custom Dropout layer that stores mask
class VisualDropout extends tf.layers.Layer {
	constructor(config) {
		super(config);
		this.rate = config.rate ?? 0.5;
		this.enabled = config.enabled ?? true;
		this.lastMask = null; // CPU boolean array
	}
	static get className() { return 'VisualDropout'; }
	call(inputs, kwargs) {
		return tf.tidy(() => {
			const x = Array.isArray(inputs) ? inputs[0] : inputs;
			if (!this.enabled) { this.lastMask = null; return x; }
			const retainProb = 1 - this.rate;
			const bern = tf.randomUniform(x.shape, 0, 1, 'float32').lessEqual(retainProb);
			const mask = bern.toFloat().div(retainProb); // inverted dropout
			// Save mask (binary)
			this.lastMask = Array.from(bern.dataSync()).map(v => v > 0 ? 1 : 0);
			return x.mul(mask);
		});
	}
	getConfig() {
		return { ...super.getConfig(), rate: this.rate, enabled: this.enabled };
	}
}

tf.serialization.registerClass(VisualDropout);

// Hardcoded 28x28 example digit (simple blob)
function createDummyDigit() {
	const w = 28, h = 28;
	const arr = new Float32Array(w * h);
	for (let y = 6; y < 22; y++) {
		for (let x = 10; x < 18; x++) {
			arr[y * w + x] = 1;
		}
	}
	return arr;
}

const inputDigit = createDummyDigit();

// UI elements
const els = {
	loss: document.getElementById('loss'),
	pred: document.getElementById('pred'),
	btnPlay: document.getElementById('btnPlay'),
	btnPause: document.getElementById('btnPause'),
	btnStep: document.getElementById('btnStep'),
	btnReset: document.getElementById('btnReset'),
	speed: document.getElementById('speed'),
	speedVal: document.getElementById('speedVal'),
	lr: document.getElementById('lr'),
	lrVal: document.getElementById('lrVal'),
	dropoutToggle: document.getElementById('dropoutToggle'),
	dropoutRate: document.getElementById('dropoutRate'),
	dropoutVal: document.getElementById('dropoutVal'),
	label: document.getElementById('label'),
	canvases: {
		net: document.getElementById('netGraph'),
	},
	showValues: document.getElementById('showValues'),
};

for (let i = 0; i < 10; i++) {
	const opt = document.createElement('option');
	opt.value = String(i);
	opt.textContent = String(i);
	els.label.appendChild(opt);
}

let state = {
	playing: false,
	intervalHandle: null,
	speed: 1, // fixed 1 Hz
	lr: 0.05,
	dropoutEnabled: true,
	dropoutRate: 0.5,
	target: 0,
	optimizer: null,
	model: null,
	dropLayer: null,
	lastDenseDeltaAbsMax: 0,
	showValues: false,
	converged: false,
	consecutiveLowLoss: 0
};

async function fetchConfig() {
	try {
		const res = await fetch('/api/config');
		const j = await res.json();
		const d = j.defaults;
		// Ignore speed from config; fix at 1 Hz
		state.lr = d.lr;
		state.dropoutRate = d.dropoutRate;
		els.lr.value = String(state.lr);
		els.lrVal.textContent = Number(state.lr).toFixed(3);
		els.dropoutToggle.checked = state.dropoutEnabled;
		els.dropoutRate.value = String(state.dropoutRate);
		els.dropoutVal.textContent = Number(state.dropoutRate).toFixed(2);
		els.label.value = String(state.target);
	} catch (e) {
		console.warn('Failed to fetch config, using defaults');
		els.lr.value = String(state.lr);
		els.lrVal.textContent = Number(state.lr).toFixed(3);
		els.dropoutToggle.checked = state.dropoutEnabled;
		els.dropoutRate.value = String(state.dropoutRate);
		els.dropoutVal.textContent = Number(state.dropoutRate).toFixed(2);
		els.label.value = String(state.target);
	}
}

function buildModel() {
	const drop = new VisualDropout({ rate: state.dropoutRate, enabled: state.dropoutEnabled, name: 'visDrop' });
	const model = tf.sequential();
	model.add(tf.layers.inputLayer({ inputShape: [28, 28, 1] }));
	model.add(tf.layers.conv2d({ filters: 8, kernelSize: 3, padding: 'same', activation: 'relu', kernelInitializer: 'glorotUniform' }));
	model.add(tf.layers.maxPooling2d({ poolSize: [2,2] }));
	model.add(tf.layers.conv2d({ filters: 16, kernelSize: 3, padding: 'same', activation: 'relu', kernelInitializer: 'glorotUniform' }));
	model.add(tf.layers.maxPooling2d({ poolSize: [2,2] }));
	model.add(tf.layers.flatten());
	model.add(drop);
	model.add(tf.layers.dense({ units: 10, kernelInitializer: 'glorotUniform' }));
	return { model, drop };
}

function resetModel() {
	if (state.model) state.model.dispose();
	const built = buildModel();
	state.model = built.model;
	state.dropLayer = built.drop;
	if (state.optimizer) state.optimizer.dispose();
	state.optimizer = tf.train.sgd(state.lr);
	state.lastDenseDeltaAbsMax = 0;
	// Faster convergence: smaller initial bias
	const dense = state.model.layers.find(l => l.getClassName && l.getClassName() === 'Dense');
	if (dense && dense.bias && dense.bias.val) {
		const wrong = ((state.target || 0) + 1) % 10;
		const bias = new Float32Array(10).fill(0);
		bias[wrong] = 1.5; // smaller bias for faster convergence
		dense.bias.val.assign(tf.tensor1d(bias));
	}
	state.converged = false;
	state.consecutiveLowLoss = 0;
}

function setLr(lr) {
	state.lr = lr;
	if (state.optimizer) { state.optimizer.dispose(); }
	state.optimizer = tf.train.sgd(state.lr);
}

function setDropout(enabled, rate) {
	state.dropoutEnabled = enabled;
	state.dropoutRate = rate;
	if (state.dropLayer) { state.dropLayer.enabled = enabled; state.dropLayer.rate = rate; }
}

// One hot target
function oneHot(label) { return tf.oneHot([label], 10).toFloat(); }

// Forward pass returning logits and dropout mask for schematic
function forward(x4d) {
	return tf.tidy(() => {
		const layers = state.model.layers;
		let t = x4d;
		t = layers[1].apply(t); // conv1
		t = layers[2].apply(t); // pool1
		t = layers[3].apply(t); // conv2
		t = layers[4].apply(t); // pool2
		t = layers[5].apply(t); // flatten
		t = layers[6].apply(t); // dropout
		const dropMask = state.dropLayer.lastMask; // may be null
		const logits = layers[7].apply(t); // dense
		return { logits, dropMask };
	});
}

// Draw network schematic across all layers (enlarged)
function drawNetworkSchematicFull(dropMask, deltaConv1Tensor, deltaConv2Tensor, deltaDenseTensor) {
	const canvas = els.canvases.net;
	if (!canvas) return;
	const ctx = canvas.getContext('2d');
	ctx.clearRect(0,0,canvas.width, canvas.height);

	// Dynamic horizontal layout across canvas width
	const layerDefs = [
		{ name: 'Input', count: 7 },
		{ name: 'Conv1', count: 8 },
		{ name: 'Pool1', count: 8 },
		{ name: 'Conv2', count: 16 },
		{ name: 'Pool2', count: 16 },
		{ name: 'Flatten', count: 16 },
		{ name: 'Dropout', count: 16 },
		{ name: 'Dense(10)', count: 10 },
	];
	const leftPad = 80, rightPad = 60;
	const usable = canvas.width - leftPad - rightPad;
	const xStep = usable / (layerDefs.length - 1);
	const yTop = 90, yGap = 24, radius = 9;

	const positions = [];
	for (let li = 0; li < layerDefs.length; li++) {
		const L = layerDefs[li];
		const x = leftPad + xStep * li;
		const pos = [];
		const totalH = (L.count - 1) * yGap;
		for (let i = 0; i < L.count; i++) {
			pos.push({ x, y: yTop + i * yGap - totalH / 2 + canvas.height / 2 });
		}
		positions.push(pos);
	}

	let conv1Out = null, conv2Out = null, denseAgg = null;
	if (deltaConv1Tensor) { const [kh, kw, inC, outC] = deltaConv1Tensor.shape; const arr = deltaConv1Tensor.arraySync(); conv1Out = new Array(outC).fill(0); for (let oc=0; oc<outC; oc++){ let s=0; for(let y=0;y<kh;y++) for(let x=0;x<kw;x++) for(let ic=0;ic<inC;ic++) s += Math.abs(arr[y][x][ic][oc]); conv1Out[oc] = s/(kh*kw*Math.max(1,inC)); } }
	if (deltaConv2Tensor) { const [kh, kw, inC, outC] = deltaConv2Tensor.shape; const arr = deltaConv2Tensor.arraySync(); conv2Out = new Array(outC).fill(0); for (let oc=0; oc<outC; oc++){ let s=0; for(let y=0;y<kh;y++) for(let x=0;x<kw;x++) for(let ic=0;ic<inC;ic++) s += Math.abs(arr[y][x][ic][oc]); conv2Out[oc] = s/(kh*kw*Math.max(1,inC)); } }
	if (deltaDenseTensor) { const arr = deltaDenseTensor.arraySync(); const features = arr.length; const buckets = 16; const bs = Math.max(1, Math.floor(features/buckets)); denseAgg = new Array(buckets).fill(0).map(()=>new Array(10).fill(0)); for(let b=0;b<buckets;b++){ for(let j=0;j<10;j++){ let s=0,c=0; for(let i=b*bs;i<Math.min(features,(b+1)*bs);i++){ s+=Math.abs(arr[i][j]); c++; } denseAgg[b][j]=c?s/c:0; } } }

	function styleFor(val, maxRef, layer) { const scaled=Math.min(1,(val||0)/(maxRef||1e-6)); const width=0.8+2.2*scaled; let color; if(layer==='conv1'){ color=`rgb(${Math.round(120+120*scaled)},90,${Math.round(230-150*scaled)})`; } else if(layer==='conv2'){ const r=Math.round(251-60*(1-scaled)); const g=Math.round(146-88*scaled); const b=Math.round(60-54*scaled); color=`rgb(${r},${g},${b})`; } else if(layer==='dense'){ const r=Math.round(134-112*scaled); const g=Math.round(239-175*scaled); const b=Math.round(172-98*scaled); color=`rgb(${r},${g},${b})`; } else { color=`rgb(${Math.round(200*scaled)},100,${Math.round(255-200*scaled)})`; } return { width, color }; }

	let maxEdge=1e-6; if(conv1Out) for(const v of conv1Out) if(v>maxEdge) maxEdge=v; if(conv2Out) for(const v of conv2Out) if(v>maxEdge) maxEdge=v; if(denseAgg) for(const row of denseAgg) for(const v of row) if(v>maxEdge) maxEdge=v; state.lastDenseDeltaAbsMax=0.9*state.lastDenseDeltaAbsMax+0.1*maxEdge; const ref=state.lastDenseDeltaAbsMax||maxEdge;

	function connectLayers(ai,bi,magProvider,tag){ const A=positions[ai], B=positions[bi]; for(let i=0;i<A.length;i++){ for(let j=0;j<B.length;j++){ const mag=magProvider?magProvider(i,j):0.1; const {width,color}=styleFor(mag,ref,tag); ctx.strokeStyle=color; ctx.lineWidth=width; ctx.beginPath(); ctx.moveTo(A[i].x,A[i].y); ctx.lineTo(B[j].x,B[j].y); ctx.stroke(); if(state.showValues&&mag>0){ const mx=(A[i].x+B[j].x)/2, my=(A[i].y+B[j].y)/2; ctx.fillStyle='#374151'; ctx.font='12px system-ui, -apple-system, Segoe UI, Roboto, Arial'; ctx.fillText(mag.toFixed(3), mx+6, my-6); } } } }

	connectLayers(0,1,(i,j)=>conv1Out?conv1Out[j]:0.05,'conv1');
	connectLayers(1,2,()=>0.015,'none');
	connectLayers(2,3,(i,j)=>conv2Out?conv2Out[j]:0.05,'conv2');
	connectLayers(3,4,()=>0.015,'none');
	connectLayers(4,5,()=>0.015,'none');
	connectLayers(5,6,()=>0.015,'none');
	connectLayers(6,7,(i,j)=>denseAgg?denseAgg[i][j]:0.05,'dense');

	function drawLayerNodes(posArr,label,maskSubset){ ctx.fillStyle='#111827'; ctx.font='14px system-ui, -apple-system, Segoe UI, Roboto, Arial'; ctx.fillText(label, posArr[0].x-32, 36); for(let i=0;i<posArr.length;i++){ const m=maskSubset?maskSubset[i]:1; ctx.beginPath(); ctx.arc(posArr[i].x,posArr[i].y,9,0,Math.PI*2); ctx.fillStyle=m?'#2563eb':'#9ca3af'; ctx.fill(); ctx.strokeStyle='#e5e7eb'; ctx.lineWidth=1; ctx.stroke(); } }

	let drop16=null; if(dropMask&&dropMask.length>=16){ const buckets=16, size=Math.floor(dropMask.length/buckets); drop16=new Array(buckets).fill(1); for(let i=0;i<buckets;i++){ let s=0; for(let k=0;k<size;k++) s+=dropMask[i*size+k]; drop16[i]=s/size>0.5?1:0; } }
	for(let li=0; li<layerDefs.length; li++){ const L=layerDefs[li]; drawLayerNodes(positions[li], L.name, L.name==='Dropout'?drop16:null); }
}

function trainStep(label) {
	const x = tf.tensor(inputDigit, [1,28,28,1]);
	const y = oneHot(label);

	const layers = state.model.layers;
	const convLayers = layers.filter(l => l.getClassName && l.getClassName() === 'Conv2D');
	const conv1Kernel = convLayers[0].kernel;
	const conv2Kernel = convLayers[1].kernel;
	const denseKernel = layers.find(l => l.getClassName && l.getClassName() === 'Dense').kernel;

	const beforeConv1 = conv1Kernel.val.clone();
	const beforeConv2 = conv2Kernel.val.clone();
	const beforeDense = denseKernel.val.clone();

	const lossFn = () => tf.tidy(() => {
		const { logits } = forward(x);
		return tf.losses.softmaxCrossEntropy(y, logits).mean();
	});

	const cg = state.optimizer.computeGradients(lossFn);
	const lossVal = cg.value.dataSync()[0];
	state.optimizer.applyGradients(cg.grads);

	const afterConv1 = conv1Kernel.val;
	const afterConv2 = conv2Kernel.val;
	const afterDense = denseKernel.val;
	const deltaConv1 = tf.tidy(() => afterConv1.sub(beforeConv1));
	const deltaConv2 = tf.tidy(() => afterConv2.sub(beforeConv2));
	const deltaDense = tf.tidy(() => afterDense.sub(beforeDense));

	const { logits, dropMask } = forward(x);
	const pred = tf.argMax(logits, 1).dataSync()[0];

	drawNetworkSchematicFull(dropMask, deltaConv1, deltaConv2, deltaDense);

	const lossNum = lossVal;
	els.loss.textContent = lossNum.toFixed(4);
	els.pred.textContent = String(pred);
	
	// Simple convergence detection: mark converged when loss < 0.05 for 5 consecutive ticks
	if (lossNum < 0.05) { 
		state.consecutiveLowLoss = (state.consecutiveLowLoss || 0) + 1; 
	} else { 
		state.consecutiveLowLoss = 0; 
	}
	if (!state.converged && state.consecutiveLowLoss >= 5) { 
		state.converged = true; 
		notify('Model converged! Loss < 0.05'); 
	}

	cg.value.dispose();
	Object.values(cg.grads).forEach(t => t.dispose());
	y.dispose();
	x.dispose();
	beforeConv1.dispose();
	beforeConv2.dispose();
	beforeDense.dispose();
	deltaConv1.dispose();
	deltaConv2.dispose();
	deltaDense.dispose();
	logits.dispose();
}

function stepOnce() { trainStep(state.target); }

function play() {
	if (state.playing) return;
	state.playing = true;
	const run = () => { if (!state.playing) return; trainStep(state.target); setTimeout(run, 1000); };
	run();
}

function pause() { state.playing = false; }

function reset() { pause(); resetModel(); }

function notify(msg){
	const d=document.createElement('div');
	d.className='toast'; d.textContent=msg; document.body.appendChild(d);
	setTimeout(()=>{ d.classList.add('show'); }, 10);
	setTimeout(()=>{ d.classList.remove('show'); d.remove(); }, 2500);
}

// Wire UI
els.btnPlay.addEventListener('click', () => { play(); });
els.btnPause.addEventListener('click', () => { pause(); });
els.btnStep.addEventListener('click', () => { pause(); stepOnce(); });
els.btnReset.addEventListener('click', () => { reset(); });
// Remove speed slider listeners
// els.speed.addEventListener('input', ... ) // removed
els.lr.addEventListener('input', (e) => { const v = Number(e.target.value); els.lrVal.textContent = v.toFixed(3); setLr(v); });
els.dropoutToggle.addEventListener('change', (e) => { setDropout(e.target.checked, state.dropoutRate); });
els.dropoutRate.addEventListener('input', (e) => { const v = Number(e.target.value); els.dropoutVal.textContent = v.toFixed(2); setDropout(state.dropoutEnabled, v); });
els.label.addEventListener('change', (e) => { state.target = Number(e.target.value); });
els.showValues.addEventListener('change', (e) => { state.showValues = e.target.checked; });

// Init
(async function init() {
	await fetchConfig();
	resetModel();
})();
