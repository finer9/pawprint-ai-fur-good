/**
 * Pawprint Client-Side ML Engine (Zero Server / Zero API Inference)
 * Executes all 4 exported JSON models (79.6 KB total) directly in browser JS.
 * Copyright (c) 2026 Joshua Finer - MIT License
 */
(function (global) {
  "use strict";

  function sigmoid(z) {
    if (z > 30) return 1.0;
    if (z < -30) return 0.0;
    return 1.0 / (1.0 + Math.exp(-z));
  }

  function evalTree(node, row) {
    while (node.length !== 1) {
      node = row[node[0]] <= node[1] ? node[2] : node[3];
    }
    return node[0];
  }

  function evalForest(trees, row, initScore) {
    let s = initScore || 0.0;
    for (let i = 0; i < trees.length; i++) {
      s += evalTree(trees[i], row);
    }
    return s;
  }

  // =========================================================================
  // MODEL 1: Calibrated Long-Stay Priority Ranker (44 features, 100 trees)
  // =========================================================================
  const POS_WORDS = new Set(["friendly","playful","sweet","gentle","loving","cute","healthy","trained","house","good","active","affectionate","calm","happy","smart","loyal"]);
  const URG_WORDS = new Set(["urgent","rescue","stray","abandoned","shelter","help","save","street","dumped","found","injured","sick","blind","disabled","senior","old"]);

  const FEATURE_LABELS_M1 = {
    Age: "Pet Age",
    Age_log1p: "Pet Age",
    Age_x_PhotoAmt: "Age-to-Photos Ratio",
    Is_baby: "Puppy / Kitten Age",
    Is_senior: "Senior Age (3+ yrs)",
    Breed1_is_mixed: "Local / Mixed Breed",
    Is_purebred_proxy: "Purebred Proxy",
    Sterilized_no: "Not Yet Sterilized",
    Sterilized_yes: "Already Sterilized",
    Vaccinated_yes: "Vaccinated",
    Dewormed_yes: "Dewormed",
    Type_is_cat: "Species (Cat)",
    PhotoAmt: "Listing Photo Count",
    Has_no_photo: "Missing Photos",
    Quantity: "Group / Litter Size",
    Fee_log1p: "Adoption Fee",
    Desc_char_len: "Profile Story Depth",
    Desc_urg_hits: "Urgent Rescue Story",
    Desc_pos_hits: "Warm Temperament Notes",
    Health_issue: "Special Medical Need",
    Color1_black: "Dark / Black Coat",
    Medical_score: "Preventive Care Score"
  };

  function extractAdoptionFeatures(pet) {
    const typeIsCat = Number(pet.Type) === 2 ? 1 : 0;
    const age = Math.min(240, Math.max(0, Number(pet.Age) || 0));
    const ageLog = Math.log1p(age);
    const isBaby = age <= 3 ? 1 : 0;
    const isSenior = age >= 36 ? 1 : 0;
    const breedMixed = pet.Breed1_is_mixed ? 1 : 0;
    const hasBreed2 = pet.Has_breed2 ? 1 : 0;
    const isPurebred = (!breedMixed && !hasBreed2) ? 1 : 0;
    const gender = Number(pet.Gender) || 1;
    const color1 = Number(pet.Color1) || 2;
    const numColors = Number(pet.Num_colors) || 2;
    const matSize = Number(pet.MaturitySize) || 2;
    const furLen = Number(pet.FurLength) || 1;
    const vacc = Number(pet.Vaccinated) || 1;
    const dew = Number(pet.Dewormed) || 1;
    const ster = Number(pet.Sterilized) || 2;
    const healthIssue = (Number(pet.Health) || 1) > 1 ? 1 : 0;
    const qty = Math.min(20, Math.max(1, Number(pet.Quantity) || 1));
    const fee = Math.min(1000, Math.max(0, Number(pet.Fee) || 0));
    const feeLog = Math.log1p(fee);
    const photoAmt = Math.min(30, Math.max(0, Number(pet.PhotoAmt) || 1));
    const videoAmt = Math.min(10, Math.max(0, Number(pet.VideoAmt) || 0));
    const state = Number(pet.State) || 41326;
    const nameStr = String(pet.Name || "").trim();
    const descStr = String(pet.Description || "");
    const words = (descStr.toLowerCase().match(/[a-z]+/g) || []);
    let posHits = 0, urgHits = 0;
    for (let i = 0; i < words.length; i++) {
      if (POS_WORDS.has(words[i])) posHits++;
      if (URG_WORDS.has(words[i])) urgHits++;
    }
    const exclCount = Math.min(10, (descStr.match(/!/g) || []).length);
    const hasContact = /\b(?:01\d|whatsapp|sms|call|contact|pm|email)\b/i.test(descStr) ? 1 : 0;
    const vaccYes = vacc === 1 ? 1 : 0;
    const dewYes = dew === 1 ? 1 : 0;
    const sterYes = ster === 1 ? 1 : 0;

    return [
      typeIsCat, age, ageLog, isBaby, isSenior,
      breedMixed, hasBreed2, isPurebred,
      gender === 1 ? 1 : 0, gender === 2 ? 1 : 0, gender === 3 ? 1 : 0,
      color1 === 1 ? 1 : 0, color1 === 2 ? 1 : 0, numColors,
      matSize, furLen,
      vaccYes, vacc === 3 ? 1 : 0, dewYes, sterYes, ster === 2 ? 1 : 0,
      healthIssue, qty, qty > 1 ? 1 : 0,
      fee, feeLog, fee > 0 ? 1 : 0,
      photoAmt, photoAmt === 0 ? 1 : 0, videoAmt, videoAmt > 0 ? 1 : 0,
      state === 41326 ? 1 : 0, state === 41401 ? 1 : 0, state === 41327 ? 1 : 0,
      nameStr.length > 0 ? 1 : 0, Math.min(40, nameStr.length),
      Math.log1p(Math.min(5000, descStr.length)),
      Math.log1p(Math.min(1000, words.length)),
      Math.min(15, posHits), Math.min(15, urgHits), exclCount, hasContact,
      ageLog / (1.0 + photoAmt),
      vaccYes + dewYes + sterYes
    ];
  }

  function predictAdoptionRisk(model, pet) {
    const x = extractAdoptionFeatures(pet);
    const rawLogit = evalForest(model.trees, x, model.init_score);
    const rawProb = sigmoid(rawLogit);
    const clamped = Math.min(1 - 1e-6, Math.max(1e-6, rawProb));
    const logit = Math.log(clamped / (1 - clamped));
    const calProb = sigmoid(model.platt.a * logit + model.platt.b);

    // Per-pet linear attribution for transparent plain-English explanations
    const expl = model.explanation_linear;
    const contribs = [];
    for (let i = 0; i < x.length; i++) {
      const fname = model.features[i];
      if (!FEATURE_LABELS_M1[fname]) continue;
      const z = (x[i] - expl.mean[i]) / (expl.std[i] || 1);
      const impact = z * expl.coef[i];
      contribs.push({ feature: fname, label: FEATURE_LABELS_M1[fname], impact });
    }
    contribs.sort((a, b) => Math.abs(b.impact) - Math.abs(a.impact));
    const seen = new Set();
    const topDrivers = [];
    for (let i = 0; i < contribs.length && topDrivers.length < 3; i++) {
      if (seen.has(contribs[i].label)) continue;
      seen.add(contribs[i].label);
      topDrivers.push(contribs[i]);
    }
    const tier = calProb >= 0.42 ? "high" : calProb >= 0.26 ? "med" : "low";
    return { prob: calProb, rawProb, tier, drivers: topDrivers, features: x };
  }

  // =========================================================================
  // MODEL 2: On-Device Pawpularity Photo Coach (68 Canvas visual features)
  // =========================================================================
  function percentileSorted(arr, p) {
    const idx = (p / 100) * (arr.length - 1);
    const lo = Math.floor(idx), hi = Math.ceil(idx);
    if (lo === hi) return arr[lo];
    return arr[lo] + (arr[hi] - arr[lo]) * (idx - lo);
  }

  function extractCanvasVisualFeatures(imgSource, origW, origH, approxBytes) {
    const S = 128;
    const c = document.createElement("canvas");
    c.width = S; c.height = S;
    const ctx = c.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(imgSource, 0, 0, S, S);
    const data = ctx.getImageData(0, 0, S, S).data;
    const N = S * S;

    const r = new Float32Array(N);
    const g = new Float32Array(N);
    const b = new Float32Array(N);
    const lum = new Float32Array(N);
    const sat = new Float32Array(N);

    let rSum = 0, gSum = 0, bSum = 0, lSum = 0, sSum = 0;
    let darkClip = 0, brightClip = 0, neutralCnt = 0, vividCnt = 0;
    let rgSum = 0, ybSum = 0;
    const histL = [0, 0, 0, 0, 0];

    for (let i = 0; i < N; i++) {
      const rv = data[i * 4] / 255.0;
      const gv = data[i * 4 + 1] / 255.0;
      const bv = data[i * 4 + 2] / 255.0;
      r[i] = rv; g[i] = gv; b[i] = bv;
      const lv = 0.299 * rv + 0.587 * gv + 0.114 * bv;
      lum[i] = lv;
      const cmax = Math.max(rv, gv, bv);
      const cmin = Math.min(rv, gv, bv);
      const sv = cmax > 1e-6 ? (cmax - cmin) / cmax : 0;
      sat[i] = sv;

      rSum += rv; gSum += gv; bSum += bv; lSum += lv; sSum += sv;
      rgSum += (rv - gv); ybSum += (0.5 * (rv + gv) - bv);
      if (lv < 0.08) darkClip++;
      if (lv > 0.92) brightClip++;
      if (sv < 0.12) neutralCnt++;
      if (sv > 0.50) vividCnt++;
      const hb = Math.min(4, Math.floor(lv * 5));
      histL[hb]++;
    }

    const rMean = rSum / N, gMean = gSum / N, bMean = bSum / N, lMean = lSum / N, sMean = sSum / N;
    const rgMean = rgSum / N, ybMean = ybSum / N;
    let rVar = 0, gVar = 0, bVar = 0, lVar = 0, sVar = 0, rgVar = 0, ybVar = 0;
    for (let i = 0; i < N; i++) {
      rVar += (r[i] - rMean) ** 2;
      gVar += (g[i] - gMean) ** 2;
      bVar += (b[i] - bMean) ** 2;
      lVar += (lum[i] - lMean) ** 2;
      sVar += (sat[i] - sMean) ** 2;
      rgVar += ((r[i] - g[i]) - rgMean) ** 2;
      ybVar += ((0.5 * (r[i] + g[i]) - b[i]) - ybMean) ** 2;
    }
    const rStd = Math.sqrt(rVar / N), gStd = Math.sqrt(gVar / N), bStd = Math.sqrt(bVar / N);
    const lStd = Math.sqrt(lVar / N), sStd = Math.sqrt(sVar / N);
    const colorfulness = Math.sqrt(rgVar / N + ybVar / N) + 0.3 * Math.sqrt(rgMean ** 2 + ybMean ** 2);

    const lumSorted = Float32Array.from(lum).sort();
    const p10 = percentileSorted(lumSorted, 10);
    const p50 = percentileSorted(lumSorted, 50);
    const p90 = percentileSorted(lumSorted, 90);

    // Laplacian & gradient on 126x126 interior
    const M = 126;
    const lap = new Float32Array(M * M);
    const grad = new Float32Array(M * M);
    let lapSum = 0, gradSum = 0, edgeCnt = 0;
    let cGradSum = 0, cGradN = 0, bGradSum = 0, bGradN = 0;
    let rotGradSum = 0, rotGradN = 0;
    const cLapVals = [];
    const bLapVals = [];

    for (let y = 1; y < S - 1; y++) {
      for (let x = 1; x < S - 1; x++) {
        const idx = y * S + x;
        const lv = -4 * lum[idx] + lum[idx - S] + lum[idx + S] + lum[idx - 1] + lum[idx + 1];
        const gx = lum[idx + 1] - lum[idx - 1];
        const gy = lum[idx + S] - lum[idx - S];
        const gv = Math.sqrt(gx * gx + gy * gy);
        const mi = (y - 1) * M + (x - 1);
        lap[mi] = lv; grad[mi] = gv;
        lapSum += lv; gradSum += gv;
        if (gv > 0.15) edgeCnt++;

        const inCenter = (y >= 32 && y < 96 && x >= 32 && x < 96);
        if (inCenter) {
          cGradSum += gv; cGradN++;
          cLapVals.push(lv);
        } else {
          bGradSum += gv; bGradN++;
          bLapVals.push(lv);
        }
        if (y >= 22 && y < 106 && x >= 22 && x < 106) {
          rotGradSum += gv; rotGradN++;
        }
      }
    }

    function arrayVar(arr) {
      let m = 0; for (let i = 0; i < arr.length; i++) m += arr[i];
      m /= arr.length || 1;
      let v = 0; for (let i = 0; i < arr.length; i++) v += (arr[i] - m) ** 2;
      return v / (arr.length || 1);
    }

    const lapVar = Math.log1p(arrayVar(lap) * 10000.0);
    const gradMean = gradSum / (M * M);
    const gradStd = Math.sqrt(arrayVar(grad));
    const centerEdge = cGradSum / (cGradN || 1);
    const borderEdge = bGradSum / (bGradN || 1);
    const subjectPop = centerEdge / Math.max(borderEdge, 1e-4);
    const centerSharp = Math.log1p(arrayVar(cLapVals) * 10000.0);
    const bgClutter = Math.log1p(arrayVar(bLapVals) * 10000.0);
    const sharpRatio = centerSharp - lapVar;
    const rotGrad = (rotGradSum / (rotGradN || 1)) / Math.max(gradMean, 1e-5);

    // Center vs border lum & sat
    let cLum = 0, bLum = 0, cSat = 0, bSat = 0, cN = 0, bN = 0;
    for (let y = 0; y < S; y++) {
      for (let x = 0; x < S; x++) {
        const idx = y * S + x;
        if (y >= 32 && y < 96 && x >= 32 && x < 96) {
          cLum += lum[idx]; cSat += sat[idx]; cN++;
        } else {
          bLum += lum[idx]; bSat += sat[idx]; bN++;
        }
      }
    }
    const centerLumDelta = cLum / cN - bLum / bN;
    const centerSatDelta = cSat / cN - bSat / bN;

    // Horizontal symmetry
    let symDiff = 0;
    for (let y = 0; y < S; y++) {
      for (let x = 0; x < 64; x++) {
        symDiff += Math.abs(lum[y * S + x] - lum[y * S + (127 - x)]);
      }
    }
    const hSym = 1.0 - symDiff / (S * 64);

    // Border std & collage seams
    function regionStd(y0, y1, x0, x1) {
      let s = 0, cnt = 0;
      for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) { s += lum[y * S + x]; cnt++; }
      const m = s / (cnt || 1);
      let v = 0;
      for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) v += (lum[y * S + x] - m) ** 2;
      return Math.sqrt(v / (cnt || 1));
    }
    const borderStd = (regionStd(0, 8, 0, S) + regionStd(S - 8, S, 0, S) + regionStd(0, S, 0, 8) + regionStd(0, S, S - 8, S)) / 4.0;
    let vSeam = 0, hSeam = 0;
    for (let i = 0; i < S; i++) {
      vSeam += Math.abs(lum[i * S + 63] - lum[i * S + 64]);
      hSeam += Math.abs(lum[63 * S + i] - lum[64 * S + i]);
    }
    const collageSeam = Math.max(vSeam / S, hSeam / S);
    const upperCContrast = regionStd(20, 72, 36, 92);

    // 3x3 spatial pyramid
    const gridLum = [], gridEdge = [];
    for (let gi = 0; gi < 3; gi++) {
      for (let gj = 0; gj < 3; gj++) {
        let ls = 0, lc = 0, es = 0, ec = 0;
        for (let y = gi * 42; y < (gi + 1) * 42; y++) {
          for (let x = gj * 42; x < (gj + 1) * 42; x++) {
            ls += lum[y * S + x]; lc++;
            if (y < 126 && x < 126) { es += grad[y * M + x]; ec++; }
          }
        }
        gridLum.push(ls / lc);
        gridEdge.push(es / (ec || 1));
      }
    }
    const lightingEvenness = Math.sqrt(arrayVar(gridLum));

    const w = origW || 640, h = origH || 640;
    const aspect = w / Math.max(h, 1);
    const logArea = Math.log1p(w * h);
    const bpp = (approxBytes || 65000) / Math.max(w * h, 1);
    const isPortrait = h > w * 1.05 ? 1 : 0;
    const isSquare = Math.abs(w - h) <= 0.05 * Math.max(w, h) ? 1 : 0;

    return [
      w, h, aspect, logArea, bpp, isPortrait, isSquare,
      rMean, gMean, bMean, rStd, gStd, bStd,
      lMean, lStd, p10, p50, p90, p90 - p10, darkClip / N, brightClip / N,
      sMean, sStd, colorfulness, rMean - bMean, neutralCnt / N, vividCnt / N,
      lapVar, gradMean, gradStd, edgeCnt / (M * M),
      centerLumDelta, centerSatDelta, centerEdge, borderEdge, subjectPop, bgClutter,
      centerSharp, sharpRatio, rotGrad, hSym, borderStd, collageSeam, lightingEvenness, upperCContrast,
      ...gridLum, ...gridEdge,
      histL[0] / N, histL[1] / N, histL[2] / N, histL[3] / N, histL[4] / N
    ];
  }

  function predictPawpularity(model, featVec) {
    const rg = model.ridge;
    let ridgePred = rg.intercept;
    for (let i = 0; i < featVec.length; i++) {
      ridgePred += ((featVec[i] - rg.mean[i]) / (rg.std[i] || 1)) * rg.coef[i];
    }
    const lgbPred = evalForest(model.trees, featVec, 0.0);
    const rawScore = model.blend_weights.ridge * ridgePred + model.blend_weights.lgbm * lgbPred;
    const score = Math.min(100, Math.max(1, rawScore));

    // Estimate percentile rank from OOF step-5 grid
    const grid = model.oof_percentiles_step5;
    let pct = 50;
    for (let i = 0; i < grid.length; i++) {
      if (score >= grid[i]) pct = i * 5;
    }

    // Evaluate coaching insights against feature quartiles
    const fIdx = {};
    for (let i = 0; i < model.features.length; i++) fIdx[model.features[i]] = i;
    const tips = model.coaching_insights.map((c) => {
      const val = featVec[fIdx[c.feature]];
      const isGood = c.good_direction === "high" ? val >= c.q50 : val <= c.q50;
      return {
        label: c.label,
        tip: c.tip,
        lift: c.empirical_quartile_lift,
        status: isGood ? "Strong" : "Can Improve",
        isGood,
        value: val
      };
    });

    return { score, percentile: pct, tips };
  }

  // =========================================================================
  // MODEL 3: Verified Engagement & Bot/Abuse Defense (18 features, 3-tier)
  // =========================================================================
  function predictAbuseRisk(model, teleObj) {
    const x = model.features.map((f) => Number(teleObj[f]) || 0);
    const lr = model.lr;
    let zLr = lr.intercept;
    for (let i = 0; i < x.length; i++) {
      zLr += ((x[i] - lr.mean[i]) / (lr.std[i] || 1)) * lr.coef[i];
    }
    const pLr = sigmoid(zLr);
    const pLgb = sigmoid(evalForest(model.trees, x, 0.0));
    let prob = model.blend_weights.lr * pLr + model.blend_weights.lgbm * pLgb;

    const reasons = [];
    if (teleObj.honeypot_triggered >= 0.5) {
      prob = Math.max(prob, 0.995);
      reasons.push("Hidden honeypot field triggered");
    }
    if (teleObj.webdriver_flag >= 0.5) reasons.push("Automated WebDriver flag detected");
    if (teleObj.quests_last_hour >= 8) reasons.push("High hourly quest velocity (" + teleObj.quests_last_hour + "/hr)");
    if (teleObj.pointer_entropy < 1.8) reasons.push("Low pointer entropy (" + Number(teleObj.pointer_entropy).toFixed(2) + ")");
    if (teleObj.coord_repeat_rate > 0.45) reasons.push("Repetitive click coordinates");
    if (teleObj.step_order_valid < 0.5) reasons.push("Out-of-order step sequence (soft step-up)");
    if (reasons.length === 0) reasons.push("Natural dwell, pointer entropy & velocity");

    let tier = "PASS";
    if (prob >= model.thresholds.hard_block || teleObj.honeypot_triggered >= 0.5) {
      tier = "HARD_BLOCK";
    } else if (prob >= model.thresholds.stepup || teleObj.step_order_valid < 0.5) {
      tier = "STEP_UP";
    }
    return { prob, tier, reasons, features: x };
  }

  // =========================================================================
  // MODEL 4: Contextual Ask Policy & Unit Economics Simulator
  // =========================================================================
  function predictOptimalAsk(model, ctxObj) {
    const x = model.context_features.map((f) => Number(ctxObj[f]) || 0);
    let best = null;
    const all = model.arm_models.map((arm) => {
      let z = arm.intercept;
      for (let i = 0; i < x.length; i++) {
        z += ((x[i] - arm.mean[i]) / (arm.std[i] || 1)) * arm.coef[i];
      }
      const pConv = sigmoid(z);
      const expNetUsd = pConv * arm.net_usd;
      const item = { arm_id: arm.arm_id, name: arm.name, label: arm.label, gross_usd: arm.gross_usd, pConv, expNetUsd };
      if (!best || expNetUsd > best.expNetUsd) best = item;
      return item;
    });
    return { best, all };
  }

  function simulateUnitEconomics(model, params) {
    const mau = Number(params.mau) || 1000;
    const questsPerMau = Number(params.questsPerMau) || 5.0;
    const sponsorPerQuest = Number(params.sponsorPerQuest) || 0.05;
    const botShare = Number(params.botShare) || 0.25;
    const studioConv = Number(params.studioConv) || 0.035;
    const avgTicket = Number(params.avgTicket) || 3.20;

    const up = model.linked_upstream_metrics;
    const humanFp = up.model3_human_hard_fp_pct / 100.0;
    const botBlocked = up.model3_tiered_bot_leakage_blocked_pct / 100.0;

    const verifiedQuests = mau * questsPerMau * (1.0 - humanFp);
    const grossSponsor = verifiedQuests * sponsorPerQuest;
    const attemptedBotQuests = (mau * questsPerMau) * (botShare / Math.max(1.0 - botShare, 0.1));
    const botSaved = attemptedBotQuests * sponsorPerQuest * botBlocked;

    const studioTxns = mau * studioConv;
    const grossStudio = studioTxns * avgTicket;
    const stripeFees = studioTxns * (avgTicket * 0.029 + 0.30);

    const grossTotal = grossSponsor + grossStudio;
    const netToShelters = grossTotal - stripeFees;
    const marginPaw = grossTotal > 0 ? (netToShelters / grossTotal) * 100 : 0;

    const cloudCost = (mau / 1000.0) * 85.0;
    const marginCloud = grossTotal > 0 ? ((grossTotal - stripeFees - cloudCost) / grossTotal) * 100 : 0;

    return {
      mau, verifiedQuests, grossSponsor, grossStudio, grossTotal,
      stripeFees, netToShelters, marginPaw, cloudCost, marginCloud,
      botSaved, petCareMonths: netToShelters / 25.0
    };
  }

  global.PawprintML = {
    evalForest,
    predictAdoptionRisk,
    extractCanvasVisualFeatures,
    predictPawpularity,
    predictAbuseRisk,
    predictOptimalAsk,
    simulateUnitEconomics
  };
})(window);
