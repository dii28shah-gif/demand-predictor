// Navigation
document.querySelectorAll('.nav-item').forEach(item => {
    item.addEventListener('click', (e) => {
        e.preventDefault();
        document.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));
        document.querySelectorAll('.view-section').forEach(s => s.classList.remove('active'));
        
        e.target.classList.add('active');
        document.getElementById(e.target.getAttribute('data-target')).classList.add('active');
        
        // Trigger resize events for plotly so tabs render graph widths correctly
        window.dispatchEvent(new Event('resize')); 
    });
});

let isLightMode = false;
function getTemplate() {
    return {
        template: isLightMode ? "plotly_white" : "plotly_dark",
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor: 'rgba(0,0,0,0)',
        xaxis: {gridcolor: isLightMode ? '#e1e4e8' : '#2d303b'},
        yaxis: {gridcolor: isLightMode ? '#e1e4e8' : '#2d303b'},
        margin: {l:40, r:10, t:30, b:20}
    };
}

document.getElementById('themeToggleBtn').addEventListener('click', () => {
    isLightMode = !isLightMode;
    if(isLightMode) {
        document.body.classList.add('light-mode');
        document.getElementById('themeIcon').innerText = "🌙";
        document.getElementById('themeText').innerText = "Dark Mode";
    } else {
        document.body.classList.remove('light-mode');
        document.getElementById('themeIcon').innerText = "☀️";
        document.getElementById('themeText').innerText = "Light Mode";
    }
    initApp();
});

async function initApp() {
    try {
        // Init Dashboard View
        const kpiRes = await fetch('/api/dashboard');
        const kpis = await kpiRes.json();
        document.getElementById('kpi-demand').innerText = kpis.kpis.demand;
        document.getElementById('kpi-wmape').innerText = kpis.kpis.wmape;
        document.getElementById('kpi-safety').innerText = kpis.kpis.safety;
        document.getElementById('kpi-risk').innerText = kpis.kpis.risk;

        Plotly.newPlot('demandTraceChart', [{x: kpis.dates, y: kpis.sales, type: 'scatter', mode: 'lines', line: {color: '#00cec9', width: 2}, fill: 'tozeroy', fillcolor: 'rgba(0, 206, 201, 0.1)'}], getTemplate(), {responsive: true});

        // Init Form Options
        const paramsRes = await fetch('/api/init_params');
        const params = await paramsRes.json();
        params.stores.forEach(s => {
            document.getElementById('storeSelect').add(new Option(s, s));
            document.getElementById('elStoreSelect').add(new Option(s, s));
            document.getElementById('hdStore').add(new Option(s, s));
        });
        params.items.forEach(i => {
            document.getElementById('itemSelect').add(new Option(i, i));
            document.getElementById('elItemSelect').add(new Option(i, i));
            document.getElementById('hdItem').add(new Option(i, i));
        });
        if(params.states) {
            params.states.forEach(s => {
                document.getElementById('hdState').add(new Option(s, s));
            });
        }
        
        // Init Pipeline
        loadPipeline();
        
        // Init Models & Insights
        loadModels();
        loadInsights();
        
        // Setup Hierarchical Cascade Locks
        document.getElementById('hdLevel').addEventListener('change', (e) => {
            const level = e.target.value;
            document.getElementById('hdState').disabled = true;
            document.getElementById('hdStore').disabled = true;
            document.getElementById('hdItem').disabled = true;
            if(level === 'state') { document.getElementById('hdState').disabled = false; }
            if(level === 'store') { document.getElementById('hdStore').disabled = false; }
            if(level === 'sku') { 
                document.getElementById('hdStore').disabled = false;
                document.getElementById('hdItem').disabled = false; 
            }
            runHierarchy();
        });
        document.getElementById('hdState').addEventListener('change', runHierarchy);
        document.getElementById('hdStore').addEventListener('change', runHierarchy);
        document.getElementById('hdItem').addEventListener('change', runHierarchy);
        document.getElementById('hdFetchBtn').addEventListener('click', runHierarchy);
        runHierarchy();
        
        // Trigger Sim
        document.getElementById('simInf').addEventListener('input', runSim);
        document.getElementById('simDis').addEventListener('input', runSim);
        document.getElementById('simWea').addEventListener('input', runSim);
        document.getElementById('simComp').addEventListener('input', runSim);
        runSim();
        
        // Trigger Elasticity
        document.getElementById('elSlider').addEventListener('input', runElasticity);
        document.getElementById('elStoreSelect').addEventListener('change', runElasticity);
        document.getElementById('elItemSelect').addEventListener('change', runElasticity);
        runElasticity();

    } catch(err) { console.error("Init Error:", err); }
}

async function loadPipeline() {
    const res = await fetch('/api/pipeline');
    const p = await res.json();
    
    Plotly.newPlot('weatherChart', [{x: p.dates, y: p.temp, name: 'Temp'}, {x: p.dates, y: p.precip, name: 'Precip'}], Object.assign({}, getTemplate(), {title: 'Environmental Signatures'}), {responsive: true});
    Plotly.newPlot('marketChart', [{x: p.dates, y: p.trends, name: 'Trends'}, {x: p.dates, y: p.confidence, name: 'Confidence'}], Object.assign({}, getTemplate(), {title: 'Market & Sentiment Signatures'}), {responsive: true});
    
    const imp = {x: [0.35, 0.20, 0.15, 0.12, 0.10, 0.08], y: ["lag_1", "lag_2", "rolling", "price", "temp", "trends"], type: 'bar', orientation: 'h', marker: {color: [0.35, 0.2, 0.15, 0.12, 0.1, 0.08], colorscale: 'Viridis'}};
    Plotly.newPlot('featureImpChart', [imp], Object.assign({}, getTemplate(), {title: 'Feature Importance Vectors', margin: {l: 100}}), {responsive: true});
}

function loadModels() {
    const data = [{x: ["Prophet", "Deep Learning", "LightGBM", "Ensemble"], y: [14.2, 10.5, 9.8, 8.4], type: 'bar', text: ["14.2%", "10.5%", "9.8%", "8.4%"], textposition: 'outside', marker: {color: [14.2, 10.5, 9.8, 8.4], colorscale: 'Purp'}}];
    Plotly.newPlot('modelCompChart', data, Object.assign({}, getTemplate(), {title: 'Backtesting Error Comparison (WMAPE %)'}), {responsive: true});
}

async function loadInsights() {
    const res = await fetch('/api/insights');
    const traces = await res.json();
    const data = Object.keys(traces).map(st => ({x: traces[st].dates, y: traces[st].sales, name: st, type: 'scatter', mode: 'none', stackgroup: 'one'}));
    Plotly.newPlot('insightsChart', data, Object.assign({}, getTemplate(), {title: 'Store-Level Stratification Volume'}), {responsive: true});
}

async function runSim() {
    const inf = parseFloat(document.getElementById('simInf').value);
    const dis = parseFloat(document.getElementById('simDis').value);
    const wea = parseFloat(document.getElementById('simWea').value);
    const comp = parseFloat(document.getElementById('simComp').value);
    
    document.getElementById('simInfVal').innerText = inf + '%';
    document.getElementById('simDisVal').innerText = dis + ' Weeks';
    document.getElementById('simWeaVal').innerText = wea;
    document.getElementById('simCompVal').innerText = 'Intensity: ' + comp;
    
    const res = await fetch('/api/scenario', {method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({inflation: inf, disruption: dis, weather: wea, competitor: comp})});
    const s = await res.json();
    
    const delta = s.scenario.reduce((a, b) => a + b, 0) - s.base.reduce((a, b) => a + b, 0);
    const deltaRound = Math.round(delta);
    const outBox = document.getElementById('simDeltaVal');
    outBox.innerText = (deltaRound > 0 ? '+' : '') + deltaRound + ' Units';
    outBox.className = deltaRound > 0 ? "neon-blue" : (deltaRound < 0 ? "neon-red" : "text-muted");
    
    Plotly.newPlot('simChart', [
        {x: s.weeks, y: s.base, name: 'Baseline Sales', mode: 'lines', line: {dash: 'dash', color: isLightMode ? 'rgba(0,0,0,0.4)' : 'rgba(255,255,255,0.4)', shape: 'spline'}},
        {x: s.weeks, y: s.scenario, name: 'Simulated Impact', mode: 'lines+markers', line: {color: deltaRound >= 0 ? '#00f2fe' : '#ff0844', width: 4, shape: 'spline'}, marker: {size: 6}, fill: 'tonexty', fillcolor: deltaRound >= 0 ? 'rgba(0, 242, 254, 0.15)' : 'rgba(255, 8, 68, 0.15)'}
    ], Object.assign({}, getTemplate(), {title: 'Volatility Differential Projection', hovermode: 'x unified', xaxis: {type: 'category', gridcolor: isLightMode ? '#e1e4e8' : '#2d303b'}}), {responsive: true});
}

// Modal Controls for Probabilities
document.getElementById('generateForecastBtn').addEventListener('click', () => {
    document.getElementById('probModal').classList.add('active');
});

document.getElementById('closeModalBtn').addEventListener('click', () => {
    document.getElementById('probModal').classList.remove('active');
});

document.getElementById('executeForecastBtn').addEventListener('click', async () => {
    document.getElementById('probModal').classList.remove('active');
    const store = document.getElementById('storeSelect').value;
    const item = document.getElementById('itemSelect').value;
    const hz = parseInt(document.getElementById('horizonInput').value);
    
    const res = await fetch('/api/forecast', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({store_id: store, item_id: item, horizon: hz})});
    const data = await res.json();
    
    if(data.error) return alert(data.error);

    Plotly.newPlot('forecastChart', [
        { x: data.dates, y: data.p90, name: 'P90 Bounds', mode: 'lines', line: {color: 'rgba(108, 92, 231, 0.4)', width: 2, shape: 'spline'} },
        { x: data.dates, y: data.p10, name: 'P10 Bounds', mode: 'lines', line: {color: 'rgba(108, 92, 231, 0.4)', width: 2, shape: 'spline'}, fill: 'tonexty', fillcolor: 'rgba(108, 92, 231, 0.15)' },
        { x: data.dates, y: data.p50, name: 'P50 (Median)', mode: 'lines+markers', line: {color: '#00f2fe', width: 4, shape: 'spline'}, marker: {size: 8, color: '#0d1117', line: {color: '#00f2fe', width: 2}} }
    ], Object.assign({}, getTemplate(), { xaxis: {type: 'category', gridcolor: isLightMode ? '#e1e4e8' : '#2d303b'}, hovermode: 'x unified' }), {responsive: true});

    let tbody = '';
    for(let i=0; i<data.dates.length; i++) tbody += `<tr><td>${data.dates[i]}</td><td>${data.p10[i]}</td><td>${data.p50[i]}</td><td>${data.p90[i]}</td></tr>`;
    document.querySelector('#forecastTable tbody').innerHTML = tbody;
});

async function runElasticity() {
    const store = document.getElementById('elStoreSelect').value;
    const item = document.getElementById('elItemSelect').value;
    const val = parseFloat(document.getElementById('elSlider').value);
    
    document.getElementById('elValText').innerText = (val > 0 ? '+' : '') + val + '%';
    if(!store || !item) return;

    try {
        const res = await fetch('/api/elasticity', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({store_id: store, item_id: item, price_change_pct: val})
        });
        const data = await res.json();
        if(data.error) return; 
        
        const delta = data.delta_sum;
        const outBox = document.getElementById('elDeltaVal');
        outBox.innerText = (delta > 0 ? '+' : '') + delta + ' Units';
        outBox.className = delta > 0 ? "neon-blue" : (delta < 0 ? "neon-red" : "text-muted");

        Plotly.newPlot('elasticityChart', [
            { x: data.weeks, y: data.baseline, name: 'Baseline Sales', mode: 'lines', line: {color: isLightMode ? 'rgba(0,0,0,0.4)' : 'rgba(255,255,255,0.4)', dash: 'dash', shape: 'spline'} },
            { x: data.weeks, y: data.impacted, name: 'Impacted Sales', mode: 'lines+markers', line: {color: delta >= 0 ? '#00f2fe' : '#ff0844', width: 4, shape: 'spline'}, marker: {size: 6}, fill: 'tonexty', fillcolor: delta >= 0 ? 'rgba(0, 242, 254, 0.15)' : 'rgba(255, 8, 68, 0.15)' }
        ], Object.assign({}, getTemplate(), { title: 'Price Elasticity Differential Curve', xaxis: {type: 'category', gridcolor: isLightMode ? '#e1e4e8' : '#2d303b'}, hovermode: 'x unified' }), {responsive: true});
        
    } catch(err) {}
}

async function runHierarchy() {
    const level = document.getElementById('hdLevel').value;
    const body = {level: level};
    if (level === 'state') body.state = document.getElementById('hdState').value;
    if (level === 'store') body.store = document.getElementById('hdStore').value;
    if (level === 'sku') {
        body.store = document.getElementById('hdStore').value;
        body.item = document.getElementById('hdItem').value;
    }

    try {
        const res = await fetch('/api/hierarchical_forecast', {
            method: 'POST', headers: {'Content-Type': 'application/json'},
            body: JSON.stringify(body)
        });
        const data = await res.json();
        
        if(data.error) {
            Plotly.purge('hdChart');
            document.getElementById('hdChart').innerHTML = `<h3 style="color:var(--text-muted); text-align:center; padding-top:40px;">${data.error}</h3>`;
            return;
        }

        const fullDates = [...data.dates, ...data.forecast_dates];
        const padHistory = new Array(data.dates.length).fill(null);
        const lastHist = data.historical[data.historical.length-1];
        
        const p50Trace = [ ...padHistory.slice(0,-1), lastHist, ...data.forecast ];
        const p10Trace = [ ...padHistory.slice(0,-1), lastHist, ...data.p10 ];
        const p90Trace = [ ...padHistory.slice(0,-1), lastHist, ...data.p90 ];
        const histTrace = [ ...data.historical, ...new Array(data.forecast_dates.length).fill(null) ];

        Plotly.newPlot('hdChart', [
            { x: fullDates, y: histTrace, name: 'Historical Volume', mode: 'lines', line: {color: isLightMode ? 'rgba(0,0,0,0.8)' : 'rgba(255,255,255,0.7)', width: 2, shape: 'spline'} },
            { x: fullDates, y: p90Trace, name: 'P90 Bounds', mode: 'lines', line: {color: 'rgba(108, 92, 231, 0.4)', width: 1, shape: 'spline'}},
            { x: fullDates, y: p10Trace, name: 'P10 Bounds', mode: 'lines', line: {color: 'rgba(108, 92, 231, 0.4)', width: 1, shape: 'spline'}, fill: 'tonexty', fillcolor: 'rgba(108, 92, 231, 0.15)'},
            { x: fullDates, y: p50Trace, name: 'Forecast P50', mode: 'lines+markers', line: {color: '#00f2fe', width: 3, shape: 'spline', dash:'dash'}, marker: {size: 6} }
        ], Object.assign({}, getTemplate(), { title: `Volume Projection: ${level.toUpperCase()} Granularity`, xaxis: {type: 'category', gridcolor: isLightMode ? '#e1e4e8' : '#2d303b'}, hovermode: 'x unified' }), {responsive: true});
        
    } catch(err) { console.log(err); }
}

window.onload = initApp;
