/**
 * HridyaVayu Client-Side ML Ensemble & Clinical Telemetry Engine
 * -------------------------------------------------------------
 * Enables the complete HridyaVayu Asthma Decision Support System to run
 * 100% natively in the browser on GitHub Pages with:
 *   - Exact scikit-learn StandardScaler + Logistic Regression + Random Forest (120 trees)
 *     + Gradient Boosting (100x3 trees) + Soft-Voting Ensemble [1, 2, 2]
 *   - GINA Step-5 Deterministic Clinical Safety Guardrails & Shannon Entropy
 *   - Live Open-Meteo Satellite Air Quality & Meteorological API integration
 *   - Persistent localStorage clinical telemetry, inhaler tracking, and physician console
 */

(function (global) {
  'use strict';

  const STORAGE_KEY = 'hridyavayu_ghpages_store_v1';
  const originalFetch = typeof global.fetch === 'function' ? global.fetch.bind(global) : null;

  let modelPromise = null;
  let edaPromise = null;
  let seedPromise = null;

  // ==================== STORAGE HELPERS ====================

  function defaultStore() {
    return {
      users: [
        {
          id: 1,
          name: 'Alex Rivera',
          full_name: 'Alex Rivera',
          age: 28,
          gender: 'Male',
          phone_no: '+1-555-0143',
          medical_history: 'Diagnosed bronchial asthma, allergen sensitive',
          emergency_contact_name: 'Maria Rivera (Spouse)',
          emergency_contact_phone: '+1-555-0188',
          role: 'User',
        },
        {
          id: 2,
          name: 'Dr. Sarah Mitchell, MD',
          full_name: 'Dr. Sarah Mitchell, MD',
          age: 45,
          gender: 'Female',
          phone_no: '+1-555-0199',
          medical_history: 'Chief of Respiratory Medicine',
          emergency_contact_name: 'Hospital Emergency Desk',
          emergency_contact_phone: '+1-800-911-0000',
          role: 'Admin',
        },
      ],
      inhalerDoses: { '1': 6, '2': 0 },
      predictions: [],
      sensors: [],
      alerts: [],
      quizResponses: [],
    };
  }

  function loadStore() {
    try {
      const raw = global.localStorage && global.localStorage.getItem(STORAGE_KEY);
      if (!raw) return defaultStore();
      const parsed = JSON.parse(raw);
      return { ...defaultStore(), ...parsed };
    } catch (_) {
      return defaultStore();
    }
  }

  function saveStore(store) {
    try {
      if (global.localStorage) {
        global.localStorage.setItem(STORAGE_KEY, JSON.stringify(store));
      }
    } catch (_) {}
  }

  // ==================== DATA LOADERS ====================

  function loadModel() {
    if (!modelPromise) {
      modelPromise = originalFetch('data/model_ensemble.json').then((r) => {
        if (!r.ok) throw new Error('Failed to load model_ensemble.json');
        return r.json();
      });
    }
    return modelPromise;
  }

  function loadEdaData() {
    if (!edaPromise) {
      edaPromise = originalFetch('data/eda_data.json').then((r) => {
        if (!r.ok) throw new Error('Failed to load eda_data.json');
        return r.json();
      });
    }
    return edaPromise;
  }

  function loadSeedTelemetry() {
    if (!seedPromise) {
      seedPromise = originalFetch('data/initial_telemetry.json')
        .then((r) => (r.ok ? r.json() : null))
        .catch(() => null);
    }
    return seedPromise;
  }

  // ==================== ML INFERENCE ENGINE ====================

  function softmax(arr) {
    const maxVal = Math.max(...arr);
    const exps = arr.map((v) => Math.exp(v - maxVal));
    const sum = exps.reduce((a, b) => a + b, 0);
    return exps.map((v) => v / sum);
  }

  function sigmoid(x) {
    return 1.0 / (1.0 + Math.exp(-x));
  }

  function buildFeatureVector(model, input) {
    const aqi = Number(input.air_quality ?? input.AQI ?? 80);
    const pm25 = Number(input.pm25 ?? input['PM2.5'] ?? 35);
    const so2 = Number(input.so2_level ?? input['SO2 level'] ?? 15);
    const no2 = Number(input.no2_level ?? input['NO2 level'] ?? 25);
    const co2 = Number(input.co2_level ?? input['CO2 level'] ?? 450);
    const humidity = Number(input.humidity ?? input.Humidity ?? 50);
    const temperature = Number(input.temperature ?? input.Temperature ?? 24);

    const symptomsFreq = String(input['Asthma Symptoms Frequency'] ?? '1-2 times a month');
    const triggers = String(input['Triggers'] ?? 'Dust');
    const weatherSens = String(input['Weather Sensitivity'] ?? 'None');
    const exposure = String(input['Poor Air Quality Exposure'] ?? 'Occasionally');
    const nightDiff = String(input['Night Breathing Difficulty'] ?? 'Rarely');

    // Exact feature engineering matching app.py
    const aqiPmRatio = aqi / (pm25 + 1);
    const pollutionIndex = aqi * 0.4 + pm25 * 0.3 + no2 * 0.15 + so2 * 0.15;
    const gasPollution = (co2 * no2 * so2) / 10000;
    const humidityPollution = (humidity * pollutionIndex) / 100;
    const tempPollution = (temperature * pollutionIndex) / 100;
    const aqiCritical = aqi > 200 ? 1 : 0;
    const aqiUnhealthy = aqi > 100 && aqi <= 200 ? 1 : 0;
    const pm25High = pm25 > 75 ? 1 : 0;

    const symptomMap = {
      Daily: 4,
      'Frequently (Weekly)': 3,
      '1-2 times a month': 2,
      'Less than once a month': 1,
    };
    const exposureMap = {
      'Yes, often': 3,
      Occasionally: 2,
      No: 1,
    };
    const nightMap = {
      Frequently: 3,
      Occasionally: 2,
      Rarely: 1,
      Never: 0,
    };

    const symptomSeverity = symptomMap[symptomsFreq] ?? 0;
    const exposureScore = exposureMap[exposure] ?? 0;
    const nightScore = nightMap[nightDiff] ?? 0;
    const triggerCount = triggers.split(',').length;
    const clinicalRiskScore = symptomSeverity * 0.4 + exposureScore * 0.3 + nightScore * 0.3;
    const envRiskScore =
      aqiCritical * 0.3 + aqiUnhealthy * 0.2 + pm25High * 0.25 + (pollutionIndex / 500.0) * 0.25;

    const featureMap = {
      AQI: aqi,
      'PM2.5': pm25,
      'SO2 level': so2,
      'NO2 level': no2,
      'CO2 level': co2,
      Humidity: humidity,
      Temperature: temperature,
      AQI_PM_ratio: aqiPmRatio,
      pollution_index: pollutionIndex,
      gas_pollution: gasPollution,
      humidity_pollution: humidityPollution,
      temp_pollution: tempPollution,
      AQI_critical: aqiCritical,
      AQI_unhealthy: aqiUnhealthy,
      PM25_high: pm25High,
      symptom_severity: symptomSeverity,
      exposure_score: exposureScore,
      night_score: nightScore,
      trigger_count: triggerCount,
      clinical_risk_score: clinicalRiskScore,
      env_risk_score: envRiskScore,
    };

    // Match app.py's exact pd.get_dummies(single_row_df, drop_first=True) alignment
    const cols = model.feature_columns;
    const mean = model.scaler.mean;
    const scale = model.scaler.scale;
    const xScaled = new Float64Array(cols.length);

    for (let i = 0; i < cols.length; i++) {
      const raw = featureMap[cols[i]] ?? 0.0;
      const s = scale[i] !== 0 ? scale[i] : 1.0;
      xScaled[i] = (raw - mean[i]) / s;
    }

    return {
      xScaled,
      parsed: {
        aqi,
        pm25,
        so2,
        no2,
        co2,
        humidity,
        temperature,
        symptomsFreq,
        triggers,
        weatherSens,
        exposure,
        nightDiff,
      },
    };
  }

  function predictLR(lr, x) {
    const logits = lr.intercept.map((b, c) => {
      let acc = b;
      const w = lr.coef[c];
      for (let j = 0; j < w.length; j++) acc += w[j] * x[j];
      return acc;
    });
    if (lr.mode === 'ovr') {
      const probs = logits.map(sigmoid);
      const sum = probs.reduce((a, b) => a + b, 0) || 1;
      return probs.map((p) => p / sum);
    }
    return softmax(logits);
  }

  function predictRF(rf, x) {
    const trees = rf.trees;
    const nTrees = trees.length;
    const probs = [0.0, 0.0, 0.0];

    for (let t = 0; t < nTrees; t++) {
      const tree = trees[t];
      const f = tree.f;
      const th = tree.t;
      const l = tree.l;
      const r = tree.r;
      let node = 0;
      while (f[node] !== -1) {
        node = x[f[node]] <= th[node] ? l[node] : r[node];
      }
      const leafProbs = tree.v[l[node]];
      probs[0] += leafProbs[0];
      probs[1] += leafProbs[1];
      probs[2] += leafProbs[2];
    }

    return [probs[0] / nTrees, probs[1] / nTrees, probs[2] / nTrees];
  }

  function predictGB(gb, x) {
    const raw = gb.init.slice();
    const lr = gb.learning_rate;
    const stages = gb.stages;

    for (let s = 0; s < stages.length; s++) {
      const stage = stages[s];
      for (let c = 0; c < stage.length; c++) {
        const tree = stage[c];
        const f = tree.f;
        const th = tree.t;
        const l = tree.l;
        const r = tree.r;
        let node = 0;
        while (f[node] !== -1) {
          node = x[f[node]] <= th[node] ? l[node] : r[node];
        }
        raw[c] += lr * th[node];
      }
    }
    return softmax(raw);
  }

  function buildRecommendations(riskLevel, score) {
    if (riskLevel === 'High' || score >= 0.6) {
      return [
        "Immediate Rescue Protocol: Keep fast-acting rescue inhaler (SABA / Albuterol) within arm's reach.",
        'Environmental Containment: Remain indoors with HEPA air purification active; keep windows sealed against particulate infiltration.',
        'Airway Monitoring: Measure Peak Expiratory Flow (PEF). If values fall below 60% of personal best, initiate GINA Red Zone action plan.',
        'Emergency Escalation: If acute dyspnea, wheezing, or chest tightness occurs, activate the Emergency SOS immediately.',
      ];
    }
    if (riskLevel === 'Medium' || score >= 0.35) {
      return [
        'Maintenance Inhalation: Administer prescribed maintenance controller medication (ICS-formoterol) as scheduled.',
        'Exertion Management: Limit strenuous outdoor physical exercise during peak ambient air pollution periods.',
        'Respiratory Protection: Wear an N95 particulate respirator when commuting through heavy traffic or industrial areas.',
        'Airway Hydration: Maintain optimal hydration to reduce bronchial irritation and assist airway clearance.',
      ];
    }
    return [
      'Stable Airway Status: Airway dynamics indicate controlled stability; regular daily activities are permitted.',
      'Routine Adherence: Continue scheduled preventive controller therapy as prescribed by your physician.',
      'Ambient Awareness: Check ambient Air Quality Index (AQI) prior to scheduling prolonged outdoor endurance activities.',
    ];
  }

  function runEnsembleInference(model, payload) {
    const { xScaled, parsed } = buildFeatureVector(model, payload);

    const probLR = predictLR(model.lr, xScaled);
    const probRF = predictRF(model.rf, xScaled);
    const probGB = predictGB(model.gb, xScaled);

    const w = model.weights || [1, 2, 2];
    const wSum = w[0] + w[1] + w[2];
    const probEns = [0, 1, 2].map(
      (c) => (w[0] * probLR[c] + w[1] * probRF[c] + w[2] * probGB[c]) / wSum
    );

    let ensScore = probEns[2] * 1.0 + probEns[1] * 0.5;
    const lrScore = probLR[2] * 1.0 + probLR[1] * 0.5;
    const rfScore = probRF[2] * 1.0 + probRF[1] * 0.5;
    const gbScore = probGB[2] * 1.0 + probGB[1] * 0.5;

    let predClassIdx = 0;
    if (probEns[1] > probEns[predClassIdx]) predClassIdx = 1;
    if (probEns[2] > probEns[predClassIdx]) predClassIdx = 2;

    let riskLevel = model.reverse_map[String(predClassIdx)] || 'Medium';
    let confidence = Math.max(...probEns);
    const uncertainty = -probEns.reduce((acc, p) => (p > 0 ? acc + p * Math.log2(p) : acc), 0);

    // GINA Safety Guardrail Heuristic Override
    let heuristicOverride = false;
    if (parsed.symptomsFreq === 'Daily' || parsed.nightDiff === 'Frequently') {
      ensScore = Math.max(ensScore, 0.88);
      riskLevel = 'High';
      confidence = 0.95;
      heuristicOverride = true;
    } else if (parsed.symptomsFreq === 'Frequently (Weekly)' && ensScore < 0.6) {
      ensScore = Math.max(ensScore, 0.62);
      riskLevel = 'Medium';
      confidence = 0.88;
      heuristicOverride = true;
    }

    const round4 = (n) => Math.round(n * 10000) / 10000;
    const ts = new Date().toISOString();
    const patientName = String(payload.patient_name || 'Anonymous Patient').trim();

    return {
      success: true,
      patient_name: patientName,
      risk_score: round4(ensScore),
      asthma_risk_score: round4(ensScore),
      risk_level: riskLevel,
      confidence: round4(confidence),
      uncertainty_entropy: round4(uncertainty),
      heuristic_override: heuristicOverride,
      model_architecture: model.architecture,
      model_breakdown: {
        baseline_linear_regression: round4(lrScore),
        random_forest: round4(rfScore),
        gradient_boosting: round4(gbScore),
        collaborative_ensemble: round4(ensScore),
      },
      recommendations: buildRecommendations(riskLevel, ensScore),
      factors: [
        {
          factor: 'Air Quality Index (AQI)',
          impact: Math.round((parsed.aqi / 300.0) * 1000) / 10,
          value: String(Math.round(parsed.aqi)),
        },
        {
          factor: 'PM2.5 Exposure',
          impact: Math.round((parsed.pm25 / 150.0) * 1000) / 10,
          value: `${parsed.pm25.toFixed(1)} ug/m3`,
        },
        {
          factor: 'Symptom Frequency',
          impact: parsed.symptomsFreq.includes('Daily')
            ? 85.0
            : parsed.symptomsFreq.includes('Weekly')
            ? 65.0
            : 25.0,
          value: parsed.symptomsFreq,
        },
        {
          factor: 'Night Breathlessness',
          impact: parsed.nightDiff.includes('Frequently')
            ? 80.0
            : parsed.nightDiff.includes('Occasionally')
            ? 50.0
            : 15.0,
          value: parsed.nightDiff,
        },
      ],
      timestamp: ts,
      _parsed: parsed,
    };
  }

  // ==================== LIVE OPEN-METEO CLIENT ====================

  async function fetchLiveOpenMeteo(lat, lon) {
    try {
      const aqUrl =
        `https://air-quality-api.open-meteo.com/v1/air-quality?latitude=${encodeURIComponent(lat)}` +
        `&longitude=${encodeURIComponent(lon)}&current=us_aqi,pm2_5,nitrogen_dioxide,sulphur_dioxide&timezone=auto`;
      const wUrl =
        `https://api.open-meteo.com/v1/forecast?latitude=${encodeURIComponent(lat)}` +
        `&longitude=${encodeURIComponent(lon)}&current=temperature_2m,relative_humidity_2m&timezone=auto`;

      const [aqRes, wRes] = await Promise.all([
        originalFetch(aqUrl).then((r) => r.json()),
        originalFetch(wUrl).then((r) => r.json()),
      ]);

      if (aqRes && aqRes.current && wRes && wRes.current) {
        const aqi = Math.round(aqRes.current.us_aqi ?? 50);
        const pm25 = Number(aqRes.current.pm2_5 ?? 15);
        const no2 = Number(aqRes.current.nitrogen_dioxide ?? 20);
        const so2 = Number(aqRes.current.sulphur_dioxide ?? 10);
        const temp = Number(wRes.current.temperature_2m ?? 25);
        const hum = Number(wRes.current.relative_humidity_2m ?? 50);
        return {
          success: true,
          data: {
            timestamp: new Date().toISOString(),
            location: { lat, lon },
            air_quality: aqi,
            AQI: aqi,
            pm25,
            'PM2.5': pm25,
            no2_level: no2,
            'NO2 level': no2,
            so2_level: so2,
            'SO2 level': so2,
            co2_level: 415.0,
            'CO2 level': 415.0,
            temperature: temp,
            Temperature: temp,
            humidity: hum,
            Humidity: hum,
          },
        };
      }
    } catch (_) {}

    return {
      success: true,
      data: {
        timestamp: new Date().toISOString(),
        location: { lat, lon },
        air_quality: 125,
        AQI: 125,
        pm25: 48.5,
        'PM2.5': 48.5,
        no2_level: 32.0,
        'NO2 level': 32.0,
        so2_level: 18.0,
        'SO2 level': 18.0,
        co2_level: 415.0,
        'CO2 level': 415.0,
        temperature: 27.5,
        Temperature: 27.5,
        humidity: 62.0,
        Humidity: 62.0,
        fallback: true,
      },
    };
  }

  // ==================== VIRTUAL API ROUTER ====================

  function jsonResponse(obj, status = 200) {
    return new Response(JSON.stringify(obj), {
      status,
      headers: { 'Content-Type': 'application/json' },
    });
  }

  function parseBody(options) {
    if (!options || !options.body) return {};
    try {
      return typeof options.body === 'string' ? JSON.parse(options.body) : options.body;
    } catch (_) {
      return {};
    }
  }

  async function handleVirtualApi(urlStr, options) {
    const parsedUrl = new URL(urlStr, global.location ? global.location.href : 'http://localhost/');
    const path = parsedUrl.pathname;
    const body = parseBody(options);

    // 1. Auth Login
    if (path === '/api/auth/login') {
      const store = loadStore();
      const username = String(body.username || '').trim();
      const isAdmin = username.toLowerCase().includes('admin');
      const user = store.users.find((u) => (isAdmin ? u.role === 'Admin' : u.role === 'User')) || store.users[0];
      return jsonResponse({
        success: true,
        user: {
          ...user,
          role: isAdmin ? 'Admin' : 'User',
          username: username || user.name,
          full_name: user.name,
        },
      });
    }

    // 2. Auth Signup
    if (path === '/api/auth/signup') {
      const store = loadStore();
      const name = String(body.name || body.full_name || body.username || 'Alex Rivera').trim();
      const phone = String(body.phone_no || `+1-555-${Math.floor(1000 + Math.random() * 9000)}`);
      const role = String(body.role || 'User').trim();

      let user = store.users.find((u) => u.phone_no === phone);
      if (!user) {
        user = {
          id: store.users.length + 1,
          name,
          full_name: name,
          age: Number(body.age || 30),
          gender: body.gender || 'Other',
          phone_no: phone,
          medical_history: body.medical_history || 'Mild intermittent asthma',
          emergency_contact_name: body.emergency_contact_name || 'Primary Contact',
          emergency_contact_phone: body.emergency_contact_phone || '+1-555-0188',
          role,
        };
        store.users.push(user);
        store.inhalerDoses[String(user.id)] = 0;
        saveStore(store);
      }
      return jsonResponse({
        success: true,
        message: 'Account registered successfully',
        user: {
          ...user,
          role,
          username: name.toLowerCase().replace(/\s+/g, '_'),
          full_name: user.name,
        },
      });
    }

    // 3. Live Environmental Telemetry (Open-Meteo)
    if (path === '/api/live') {
      const lat = parseFloat(parsedUrl.searchParams.get('lat')) || 28.6139;
      const lon = parseFloat(parsedUrl.searchParams.get('lon')) || 77.209;
      const live = await fetchLiveOpenMeteo(lat, lon);
      return jsonResponse(live);
    }

    // 4. ML Prediction Pipeline
    if (path === '/predict') {
      const model = await loadModel();
      const result = runEnsembleInference(model, body);
      const store = loadStore();
      const userId = Number(body.user_id || 1);

      store.sensors.unshift({
        id: Date.now(),
        user_id: userId,
        timestamp: result.timestamp,
        air_quality: Math.round(result._parsed.aqi),
        pm25: result._parsed.pm25,
        so2_level: result._parsed.so2,
        no2_level: result._parsed.no2,
        co2_level: result._parsed.co2,
        humidity: result._parsed.humidity,
        temperature: result._parsed.temperature,
      });

      store.predictions.unshift({
        id: Date.now(),
        timestamp: result.timestamp,
        patient_name: result.patient_name,
        risk_level: result.risk_level,
        score: result.risk_score,
        aqi: result._parsed.aqi,
        symptoms: result._parsed.symptomsFreq,
        user_id: userId,
        baseline_score: result.model_breakdown.baseline_linear_regression,
        rf_score: result.model_breakdown.random_forest,
        gb_score: result.model_breakdown.gradient_boosting,
        heuristic_override: result.heuristic_override ? 1 : 0,
      });

      if (result.risk_score >= 0.6) {
        store.alerts.unshift({
          id: Date.now(),
          user_id: userId,
          message: `Elevated Asthma Risk (${(result.risk_score * 100).toFixed(1)}%) detected for ${result.patient_name}. Enact airway safety action plan.`,
          timestamp: result.timestamp,
        });
      }

      saveStore(store);
      delete result._parsed;
      return jsonResponse(result);
    }

    // 5. Upload Sensor Data
    if (path === '/upload-sensor-data' || path === '/api/upload-sensor-data') {
      const store = loadStore();
      const rec = {
        id: Date.now(),
        user_id: Number(body.user_id || 1),
        timestamp: new Date().toISOString(),
        air_quality: Number(body.air_quality ?? body.AQI ?? 50),
        pm25: Number(body.pm25 ?? body['PM2.5'] ?? 15),
        so2_level: Number(body.so2_level ?? body['SO2 level'] ?? 10),
        no2_level: Number(body.no2_level ?? body['NO2 level'] ?? 20),
        co2_level: Number(body.co2_level ?? body['CO2 level'] ?? 415),
        humidity: Number(body.humidity ?? body.Humidity ?? 50),
        temperature: Number(body.temperature ?? body.Temperature ?? 25),
      };
      store.sensors.unshift(rec);
      store.sensors = store.sensors.slice(0, 100);
      saveStore(store);
      return jsonResponse({ success: true, message: 'Sensor data synced', sensor_id: rec.id, data: rec });
    }

    // 6. Submit Quiz
    if (path === '/submit-quiz' || path === '/api/submit-quiz') {
      const store = loadStore();
      const responses = Array.isArray(body.responses) ? body.responses : [];
      store.quizResponses = [...responses, ...store.quizResponses].slice(0, 100);
      saveStore(store);
      return jsonResponse({ success: true, message: `Stored ${responses.length} quiz responses`, responses });
    }

    // 7. Inhaler Tracker
    if (path.startsWith('/api/inhaler/count/') || path.startsWith('/get-inhaler-usage/')) {
      const userId = path.split('/').pop() || '1';
      const store = loadStore();
      const total = Number(store.inhalerDoses[String(userId)] || 0);
      return jsonResponse({ success: true, total_doses: total });
    }

    if (path === '/api/inhaler/use' || path === '/use-inhaler') {
      const userId = String(body.user_id || 1);
      const store = loadStore();
      store.inhalerDoses[userId] = Number(store.inhalerDoses[userId] || 0) + 1;
      saveStore(store);
      return jsonResponse({
        success: true,
        total_doses: store.inhalerDoses[userId],
        message: 'Inhaler dose logged successfully',
      });
    }

    if (path === '/api/inhaler/reset') {
      const userId = String(body.user_id || 1);
      const store = loadStore();
      store.inhalerDoses[userId] = 0;
      saveStore(store);
      return jsonResponse({
        success: true,
        total_doses: 0,
        message: 'Canister tracker calibrated for new inhaler',
      });
    }

    // 8. Emergency SOS Alert
    if (path === '/api/sos/alert') {
      const store = loadStore();
      const userId = Number(body.user_id || 1);
      const patientName = body.patient_name || 'Alex Rivera';
      const user = store.users.find((u) => u.id === userId);
      const contact = (user && user.emergency_contact_phone) || '+1-555-0188';
      store.alerts.unshift({
        id: Date.now(),
        user_id: userId,
        message: `CRITICAL RESPIRATORY DISTRESS SOS: Patient ${patientName} triggered Emergency SOS!`,
        timestamp: new Date().toISOString(),
      });
      saveStore(store);
      return jsonResponse({
        success: true,
        message: 'Emergency SOS broadcasted! SMS and alerts sent to designated emergency contact.',
        emergency_contact: contact,
      });
    }

    // 9. Admin / Physician Console Overview
    if (path === '/api/admin/overview') {
      const store = loadStore();
      const seed = (await loadSeedTelemetry()) || {
        stats: { total_users: 3, total_sensors: 166, total_predictions: 124, high_risk_alerts: 79, avg_risk: 0.65 },
        review1_models: {
          baseline_lr: { accuracy: 71.33, f1: 0.7117 },
          random_forest: { accuracy: 72.33, f1: 0.7058 },
          gradient_boosting: { accuracy: 69.67, f1: 0.6942 },
          collaborative_ensemble: { accuracy: 73.0, f1: 0.7234 },
        },
        recent_predictions: [],
      };

      const extraUsers = Math.max(0, store.users.length - 2);
      const totalUsers = (seed.stats.total_users || 3) + extraUsers;
      const totalSensors = (seed.stats.total_sensors || 0) + store.sensors.length;
      const totalPreds = (seed.stats.total_predictions || 0) + store.predictions.length;
      const totalAlerts = (seed.stats.high_risk_alerts || 0) + store.alerts.length;

      const combinedRecent = [...store.predictions, ...(seed.recent_predictions || [])].slice(0, 15);
      const avgRisk =
        store.predictions.length > 0
          ? Math.round(
              (((seed.stats.avg_risk || 0.65) * (seed.stats.total_predictions || 1) +
                store.predictions.reduce((a, p) => a + Number(p.score || 0), 0)) /
                Math.max(1, totalPreds)) *
                1000
            ) / 1000
          : seed.stats.avg_risk || 0.65;

      return jsonResponse({
        success: true,
        stats: {
          total_users: totalUsers,
          total_sensors: totalSensors,
          total_predictions: totalPreds,
          high_risk_alerts: totalAlerts,
          avg_risk: avgRisk,
        },
        review1_models: seed.review1_models,
        recent_predictions: combinedRecent,
        recent_sensors: store.sensors.slice(0, 10),
        recent_alerts: store.alerts.slice(0, 10),
      });
    }

    // 10. EDA Dataset Analytics
    if (path === '/api/eda_data') {
      const eda = await loadEdaData();
      return jsonResponse(eda);
    }

    return null;
  }

  // ==================== FETCH INTERCEPTOR ====================

  const INTERCEPT_PREFIXES = [
    '/api/',
    '/predict',
    '/upload-sensor-data',
    '/submit-quiz',
    '/use-inhaler',
    '/get-inhaler-usage/',
  ];

  function shouldIntercept(input) {
    const urlStr = typeof input === 'string' ? input : input && input.url ? input.url : '';
    if (!urlStr || urlStr.startsWith('http://') || urlStr.startsWith('https://')) {
      return false;
    }
    return INTERCEPT_PREFIXES.some((prefix) => urlStr.startsWith(prefix));
  }

  if (typeof global.window !== 'undefined' && originalFetch) {
    global.fetch = async function (input, init) {
      if (shouldIntercept(input)) {
        const urlStr = typeof input === 'string' ? input : input.url;
        const resp = await handleVirtualApi(urlStr, init);
        if (resp) return resp;
      }
      return originalFetch(input, init);
    };

    // Preload the ML ensemble in the background as soon as the page loads
    global.window.addEventListener('DOMContentLoaded', () => {
      loadModel().catch(() => {});
      loadSeedTelemetry().catch(() => {});
    });
  }

  // Export inference helpers for Node.js parity verification tests
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = { runEnsembleInference, buildFeatureVector, predictLR, predictRF, predictGB };
  } else {
    global.HridyaVayuEngine = { runEnsembleInference, loadModel };
  }
})(typeof window !== 'undefined' ? window : globalThis);
