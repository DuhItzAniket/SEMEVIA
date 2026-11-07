(() => {
  'use strict';
  const $ = (id) => document.getElementById(id);
  const el = (tag, text, cls) => { const e = document.createElement(tag); if (text != null) e.textContent = text; if (cls) e.className = cls; return e; };
  const pct = (v) => (100 * v).toFixed(1) + '%';
  const reduced = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const store = {   // localStorage can be blocked (private mode, policies): every access is optional
    get(k, d) { try { const v = localStorage.getItem(k); return v == null ? d : JSON.parse(v); } catch (e) { return d; } },
    set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); return true; } catch (e) { return false; } },
    del(k) { try { localStorage.removeItem(k); } catch (e) { /* ignore */ } },
  };
  const setStatus = (node, text, kind) => { node.textContent = text; node.className = 'status' + (kind ? ' ' + kind : ''); };

  const form = $('form'), file = $('file'), analyze = $('analyze'), reset = $('reset'), status = $('status');
  const CARDS = ['result', 'verdict', 'pred-card', 'passport-card', 'challenge-card', 'ref-card', 'proc-card', 'cmp-card',
    'record-card', 'vehicles-card', 'explain-card'];
  let generation = 0, current = null, currentFile = null, challenge = null, showAll = false, challengeBusy = false, explainBusy = false;
  let shownFile = null;      // the photo behind the result on screen (Compare re-runs it); independent of the intake selection
  let analysing = 0;         // generation id of the single analysis in flight (0 = none)
  let intake = 'single', READY = null;

  // ---------------------------------------------------------------- theme
  const root = document.documentElement;
  const systemDark = () => window.matchMedia('(prefers-color-scheme: dark)').matches;
  const effectiveTheme = () => root.dataset.theme || (systemDark() ? 'dark' : 'light');
  const syncTheme = () => {
    const t = effectiveTheme();
    $('theme-toggle').setAttribute('aria-label', t === 'dark' ? 'Switch to light theme' : 'Switch to dark theme');
    $('theme-color').setAttribute('content', t === 'dark' ? '#0e1013' : '#f4f1ea');
  };
  $('theme-toggle').addEventListener('click', () => {
    const next = effectiveTheme() === 'dark' ? 'light' : 'dark';
    root.dataset.theme = next; store.set('semevia.theme', next); syncTheme();
  });
  window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', syncTheme);
  syncTheme();

  // ---------------------------------------------------------------- readiness and model description
  const ARCH = { efficientnet_b0: 'EfficientNet-B0', convnext_base: 'ConvNeXt-Base', efficientnet_v2_s: 'EfficientNetV2-S',
    dinov2_vitb14: 'DINOv2 ViT-B/14' };
  const archList = (a) => a.length < 2 ? a.join('') : a.slice(0, -1).join(', ') + ' and ' + a[a.length - 1];
  fetch('/readyz').then(r => r.json()).then(d => {
    READY = d;
    if (!d.ready) { $('ready').textContent = 'Service not ready: ' + (d.reasons || []).join('; '); $('ready').className = 'ready off'; return; }
    $('ready').textContent = d.recognition ? 'Online' : 'Online · detection only';
    $('ready').className = 'ready on';
    $('ready').title = `${d.backbone || ''} · ${d.calibration_kind || ''} calibration · ${d.detector} · bundle ${d.bundle_id}`;
    if (!d.recognition) $('modes').hidden = true;
    const members = (d.members || []).map(m => ARCH[m] || m);
    if (members.length > 1) {
      const n = ['', 'one', 'two', 'three', 'four', 'five', 'six'][members.length] || String(members.length);
      $('step-identify').textContent = `An ensemble of ${n} fine-tuned networks (${archList(members)}) plus classical shape, edge, colour and texture features scores 196 categories.`;
    } else if (members.length === 1) {
      $('step-identify').textContent = `A fine-tuned ${members[0]} plus classical shape, edge, colour and texture features scores 196 categories.`;
    }
    const f = d.features || {};
    $('all-wrap').hidden = !f.all_vehicles;
    if (f.all_vehicles) $('step-detect').textContent = 'YOLO11n finds cars, buses and trucks; the largest one is the case, and every other car can be named too.';
    syncAllSwitch();
  }).catch(() => { $('ready').textContent = 'Service unreachable.'; $('ready').className = 'ready off'; });

  const mode = () => (document.querySelector('input[name=mode]:checked') || {}).value || '';
  const syncAllSwitch = () => {
    const off = mode() === 'classical';
    $('all-vehicles').disabled = off;
    $('all-note').textContent = off ? 'not available for the classical model' : 'deep and hybrid only';
  };
  // A model change applies to the next analysis; the result on screen (or in flight) keeps its own mode label.
  document.querySelectorAll('input[name=mode]').forEach(r => r.addEventListener('change', syncAllSwitch));

  // ---------------------------------------------------------------- intake: single / batch, files, drop, paste
  const drop = $('drop'), dropName = $('drop-name'), dropHint = dropName.textContent;
  const dropText = $('drop-text'), dropTextHtml = dropText.innerHTML, thumb = $('drop-thumb');
  let thumbUrl = null, batchFiles = [];
  const isImage = (f) => f && (f.type.startsWith('image/') || /\.(jpe?g|png|webp|bmp|mpo)$/i.test(f.name));

  const setIntake = (which) => {
    intake = which;
    $('tab-single').setAttribute('aria-selected', String(which === 'single'));
    $('tab-batch').setAttribute('aria-selected', String(which === 'batch'));
    file.multiple = which === 'batch';
    file.value = '';
    currentFile = null; batchFiles = [];
    showSelection();
  };
  $('tab-single').addEventListener('click', () => setIntake('single'));
  $('tab-batch').addEventListener('click', () => setIntake('batch'));
  [$('tab-single'), $('tab-batch')].forEach(t => t.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') { const o = t.id === 'tab-single' ? $('tab-batch') : $('tab-single'); o.focus(); o.click(); }
  }));

  const showSelection = () => {
    drop.querySelectorAll('.stack').forEach(n => n.remove());
    if (thumbUrl) { URL.revokeObjectURL(thumbUrl); thumbUrl = null; }
    thumb.hidden = true; thumb.removeAttribute('src');
    if (intake === 'single') {
      const f = currentFile;
      drop.classList.toggle('has-file', !!f);
      if (f) {
        thumbUrl = URL.createObjectURL(f); thumb.src = thumbUrl; thumb.hidden = false;
        dropText.textContent = f.name;
        dropName.textContent = `${(f.size / 1048576).toFixed(1)} MB · ready to analyze · click to change`;
      } else { dropText.innerHTML = dropTextHtml; dropName.textContent = dropHint; }
      $('analyze-label').textContent = 'Analyze photo';
      analyze.disabled = !f;
    } else {
      const n = batchFiles.length;
      drop.classList.toggle('has-file', n > 0);
      if (n) {
        const stack = el('span', null, 'stack');
        batchFiles.slice(0, 4).forEach(f => { const i = el('img'); i.alt = ''; i.src = URL.createObjectURL(f); i.onload = () => URL.revokeObjectURL(i.src); stack.appendChild(i); });
        drop.insertBefore(stack, dropText);
        dropText.textContent = `${n} photo${n === 1 ? '' : 's'} selected`;
        dropName.textContent = 'click or drop to add more · analysed one at a time';
      } else {
        dropText.innerHTML = '<strong>Choose several photos</strong>, or drop them here';
        dropName.textContent = dropHint;
      }
      $('analyze-label').textContent = n ? `Analyze ${n} photo${n === 1 ? '' : 's'}` : 'Analyze photos';
      analyze.disabled = !n || batchRunning;
    }
  };
  thumb.addEventListener('error', () => { thumb.hidden = true; });

  const takeFiles = (list) => {
    const files = Array.from(list || []).filter(isImage);
    if (!files.length) { setStatus(status, 'That file is not an image. Choose a JPEG, PNG, WEBP or BMP photo.', 'error'); return; }
    generation++;
    setStatus(status, '');
    if (files.length > 1 && intake === 'single') setIntake('batch');
    if (intake === 'single') currentFile = files[0];
    else batchFiles = batchFiles.concat(files).slice(0, 60);
    showSelection();
  };
  file.addEventListener('change', () => { if (file.files.length) takeFiles(file.files); file.value = ''; });
  ['dragenter', 'dragover'].forEach(ev => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add('over'); }));
  ['dragleave', 'drop'].forEach(ev => drop.addEventListener(ev, () => drop.classList.remove('over')));
  drop.addEventListener('drop', (e) => { e.preventDefault(); if (e.dataTransfer && e.dataTransfer.files) takeFiles(e.dataTransfer.files); });
  document.addEventListener('paste', (e) => {
    const items = e.clipboardData && e.clipboardData.files;
    if (items && items.length && Array.from(items).some(isImage)) { e.preventDefault(); takeFiles(items); }
  });

  const hideResults = () => { CARDS.forEach(c => { $(c).hidden = true; }); $('results').hidden = true; };
  // The button's id "reset" shadows form.reset (named controls become form properties), so call the native method.
  reset.addEventListener('click', () => {
    generation++; HTMLFormElement.prototype.reset.call(form);
    currentFile = null; shownFile = null; batchFiles = []; current = null; challenge = null;
    hideResults(); setStatus(status, ''); syncAllSwitch(); showSelection();
    window.scrollTo({ top: 0, behavior: reduced() ? 'auto' : 'smooth' });
  });

  // ---------------------------------------------------------------- server calls
  const postPredict = async (f, m, all) => {
    const fd = new FormData();
    fd.append('file', f, f.name || 'photo.jpg');
    fd.append('mode', m);
    if (all) fd.append('all_vehicles', '1');
    const r = await fetch('/predict', { method: 'POST', body: fd });
    return r.json();
  };

  // ---------------------------------------------------------------- animations
  const countUp = (node, to, fmt, ms = 900) => {
    if (reduced() || !isFinite(to)) { node.textContent = fmt(to); return; }
    const t0 = performance.now();
    const step = (t) => {
      const k = Math.min(1, (t - t0) / ms), e = 1 - Math.pow(1 - k, 3);
      node.textContent = fmt(to * e);
      if (k < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  };
  const reveal = (ids) => {
    ids.filter(id => !$(id).hidden).forEach((id, i) => {
      const n = $(id); n.classList.remove('reveal'); void n.offsetWidth; n.style.setProperty('--i', i); n.classList.add('reveal');
    });
  };

  // ---------------------------------------------------------------- detection figure
  const labelFor = (resp, detScore) => {
    const p = resp.prediction;
    const base = `vehicle ${(detScore * 100).toFixed(0)}% det`;
    if (!p.available || !p.top5.length) return base;
    const st = resp.passport && resp.passport.decision_state;
    if (st === 'rejected' || st === 'inadequate') return `not verified · ${base}`;
    return `${p.top5[0].name} · ${pct(p.top5[0].score)}`;
  };
  const VSHORT = { exact_candidate: 'identified', ambiguous: 'narrowed', inadequate: 'unclear', rejected: 'not verified', comparison_only: 'uncalibrated' };

  const drawBoxes = (resp) => {
    const stage = $('stage');
    stage.querySelectorAll('.bbox').forEach(n => n.remove());
    const W = resp.input.width, H = resp.input.height, det = resp.detection;
    let n = 0;
    const add = (box, cls, label, idx, num) => {
      const d = el('div', null, 'bbox ' + cls);
      const [l, t, r, b] = box;
      Object.assign(d.style, { left: (100 * l / W) + '%', top: (100 * t / H) + '%', width: (100 * (r - l) / W) + '%', height: (100 * (b - t) / H) + '%' });
      d.style.setProperty('--i', n++);
      if (idx != null) d.dataset.index = idx;
      if (label) {
        const tg = el('span', null, 'tag' + (t / H < 0.06 ? ' inside' : ''));
        if (num != null) { tg.appendChild(el('b', String(num))); tg.appendChild(el('span', ' · ' + label, 'tag-text')); }
        else tg.textContent = label;
        d.appendChild(tg);
      }
      stage.appendChild(d);
    };
    const cp = det.classical_proposal;
    const veh = resp.vehicles || null;
    if (veh && veh.length) {
      const shown = new Set(veh.map(v => v.index));
      (det.candidates || []).forEach((c, i) => { if (!shown.has(i)) add(c.box, '', null, i); });
      veh.slice().reverse().forEach((v) => {
        const k = veh.indexOf(v) + 1, top = v.top3 && v.top3[0];
        const lab = v.primary ? labelFor(resp, v.detector_score)
          : `${top ? top.name : 'vehicle'}${['rejected', 'inadequate'].includes(v.decision_state) ? ' (not verified)' : ''}`;
        add(v.box, v.primary ? 'primary' : 'vehicle', lab, v.index, k);
      });
    } else {
      (det.candidates || []).forEach((c, i) => add(c.box, !cp && i === det.selected_index ? 'primary' : '',
        !cp && i === det.selected_index ? labelFor(resp, c.score) : null, i));
    }
    if (cp && cp.box) add(cp.box, 'primary', cp.fallback ? 'no contour box · whole image analysed' : `classical proposal ${cp.score.toFixed(2)}`);
  };

  // ---------------------------------------------------------------- panels
  const renderPrediction = (resp) => {
    const p = resp.prediction, pp = resp.passport;
    $('pred-card').hidden = !p.available;
    if (!p.available) return;
    $('pred-h').textContent = pp.decision_state === 'rejected' ? 'Diagnostic guesses, unverified' : 'Best guess (ordinary prediction)';
    $('pred-label').textContent = p.calibrated ? 'Calibrated confidence' : 'Uncalibrated score (comparison mode)';
    const ol = $('top5'); ol.replaceChildren();
    p.top5.forEach(c => {
      const li = el('li');
      li.style.setProperty('--p', Math.max(0, Math.min(1, c.score)));
      li.appendChild(el('span', `${c.make} ${c.model}, ${c.year}`));
      li.appendChild(el('span', pct(c.score), 'score'));
      ol.appendChild(li);
    });
  };

  const STATE_TEXT = {
    exact_candidate: 'One category in the candidate set',
    ambiguous: 'Several categories remain',
    rejected: 'Could not verify a supported category',
    inadequate: 'Insufficient evidence for a narrower answer',
    detection_failed: 'No supported vehicle target found',
    comparison_only: 'Comparison mode: Passport calibration unavailable',
    unavailable: 'Passport unavailable in this build',
  };
  const REASON = { max_probability_below_reject_threshold: 'the top score is below the reject threshold',
    empty_candidate_set: 'no category passed the calibrated threshold', no_shared_make: 'the remaining candidates differ in make',
    no_shared_family: 'the remaining candidates differ in model', no_vehicle: 'no vehicle was detected',
    no_eligible_detection: 'no car, bus or truck was detected', no_prediction: 'no prediction was made',
    no_matching_calibration_bundle: 'this mode has no calibration', specificity_make: 'only the make is certain',
    specificity_family: 'only the make and model are certain',
    far_from_training_references: 'the photo looks unlike every supported training car (nearest-reference similarity below the frozen limit)' };
  const isNovel = (pp) => !!(pp && pp.reason_codes && pp.reason_codes.includes('far_from_training_references'));
  const simText = (pp) => (pp && pp.nearest_reference_similarity != null && pp.similarity_threshold != null)
    ? `nearest training reference similarity ${pp.nearest_reference_similarity.toFixed(3)}, limit ${pp.similarity_threshold.toFixed(3)}` : '';

  const renderPassport = (resp) => {
    const pp = resp.passport;
    const card = $('passport-card');
    card.hidden = !resp.prediction.available && pp.decision_state !== 'detection_failed';
    if (card.hidden) return;
    const ms = resp.model_status || {};
    $('pp-dev').textContent = ms.calibration_kind === 'development'
      ? 'Development calibration (tuning data). The 90% target is a population-level setting, not the probability that this result is correct, and no coverage claim applies yet.'
      : (ms.calibration_kind === 'final'
        ? 'Calibrated on 815 held-out images to contain the true car 90% of the time (for the 196 supported models).' : '');
    $('pp-dev').hidden = !$('pp-dev').textContent;
    let text = STATE_TEXT[pp.decision_state] || pp.decision_state;
    const spec = pp.specificity;
    if (pp.decision_state === 'exact_candidate' && pp.accepted_identity) text += `: ${pp.accepted_identity.name}. This can still be wrong.`;
    if (pp.decision_state === 'rejected' && isNovel(pp)) text = 'Not verified: the photo looks unlike every supported training car';
    if (pp.decision_state === 'ambiguous' && spec) text += spec.level === 'family' ? `. Supported answer: ${spec.label} family.` : `. Supported answer: make ${spec.label}.`;
    $('pp-state').textContent = text;
    const reasons = [];
    if (spec && spec.unresolved && spec.unresolved.length) reasons.push(spec.unresolved.join('; '));
    if (pp.reason_codes && pp.reason_codes.length) reasons.push('Why: ' + pp.reason_codes.map(c => REASON[c] || c.replace(/_/g, ' ')).join('; '));
    if (isNovel(pp) && simText(pp)) reasons.push(`Open-set check: ${simText(pp)}; a high class score alone is not enough`);
    $('pp-reason').textContent = reasons.join('. ');
    const cands = pp.candidates || [];
    $('cand-wrap').hidden = pp.decision_state === 'comparison_only';
    $('cand-h').textContent = pp.candidate_set_is_failure_convention ? 'Candidate set: all 196 categories (failure convention)'
      : `Candidate set: ${pp.candidate_count} categor${pp.candidate_count === 1 ? 'y' : 'ies'}`;
    const ol = $('cands'); ol.replaceChildren();
    (showAll ? cands : cands.slice(0, 5)).forEach(c => {
      const li = el('li');
      li.style.setProperty('--p', Math.max(0, Math.min(1, c.score)));
      li.appendChild(el('span', `${c.make} ${c.model}, ${c.year}`));
      li.appendChild(el('span', pct(c.score), 'score'));
      ol.appendChild(li);
    });
    $('show-all').hidden = cands.length <= 5;
    $('show-all').textContent = showAll ? 'Show first 5' : `Show all ${cands.length}`;
  };
  $('show-all').addEventListener('click', () => { showAll = !showAll; if (current) renderPassport(current); });

  const VERDICT = {
    exact_candidate: ['ok', 'Identified'], ambiguous: ['partial', 'Narrowed down'], inadequate: ['partial', 'Not enough evidence'],
    rejected: ['bad', 'Not verified'], detection_failed: ['bad', 'No vehicle found'], comparison_only: ['info', 'Comparison mode'],
    unavailable: ['info', 'Detection only'],
  };
  const MODE_NAMES = { classical: 'Classical', deep: 'Deep', hybrid: 'Hybrid' };
  const RING = 2 * Math.PI * 52;

  const renderVerdict = (resp) => {
    const v = $('verdict'), pp = resp.passport || {}, p = resp.prediction || {};
    v.classList.remove('loading');
    const state = resp.status === 'no_vehicle' ? 'detection_failed' : pp.decision_state;
    const [kind, chip] = VERDICT[state] || ['info', state || 'Result'];
    const top = p.available && p.top5 && p.top5.length ? p.top5[0] : null;
    let title = '', sub = '', meter = top ? top.score : 0;
    const spec = pp.specificity;
    if (state === 'exact_candidate' && pp.accepted_identity) {
      title = pp.accepted_identity.name;
      sub = `Calibrated score ${pct(top ? top.score : 0)}. The candidate set holds this category only; it can still be wrong.`;
    } else if (state === 'ambiguous' && spec) {
      title = spec.level === 'family' ? `${spec.label}` : `Make: ${spec.label}`;
      sub = `${pp.candidate_count} categories remain` + (spec.unresolved && spec.unresolved.length ? ` (${spec.unresolved.join('; ')})` : '') + '. The answer stops where the evidence does.';
    } else if (state === 'inadequate') {
      title = 'Several makes remain';
      sub = top ? `Best guess ${top.name} (${pct(top.score)}) is not supported by the candidate set.` : 'The candidate set spans more than one make.';
    } else if (state === 'rejected' && isNovel(pp)) {
      title = 'Unlike every supported car';
      const st = simText(pp);
      sub = (top ? `Best guess ${top.name} (${pct(top.score)}), but ` : '') +
        `this photo looks unlike all training photos of the 196 supported models${st ? ` (${st})` : ''}, so the answer is not verified even though the score ${top && top.score >= 0.5 ? 'is high' : 'may look plausible'}. It is probably a model outside the 196 categories.`;
    } else if (state === 'rejected') {
      title = 'Could not verify a supported category';
      sub = top ? `Best guess ${top.name} scored ${pct(top.score)}, below the reject threshold. It may be a model outside the 196 categories.` : '';
    } else if (state === 'detection_failed') {
      title = 'No car, bus or truck detected';
      sub = 'Try a clearer photo with the whole vehicle visible.'; meter = 0;
    } else if (state === 'comparison_only' && top) {
      title = top.name;
      sub = `Comparison mode (${resp.active_mode}): uncalibrated score ${pct(top.score)}. Switch to Hybrid for the Passport.`;
    } else if (top) {
      title = top.name; sub = `Score ${pct(top.score)}.`;
    } else {
      title = 'Vehicle detected'; sub = p.unavailable_reason || ''; meter = 0;
    }
    if (resp.vehicles && resp.vehicles.length > 1) sub += ` ${resp.vehicles.length} vehicles were identified; see “All cars in this photo”.`;
    v.dataset.kind = kind;
    $('v-chip').textContent = chip;
    $('v-mode').textContent = MODE_NAMES[resp.active_mode] || resp.active_mode || '';
    $('v-title').textContent = title;
    $('v-sub').textContent = sub;
    const m = Math.max(0, Math.min(1, meter));
    $('v-score-cap').textContent = top ? (p.calibrated ? 'calibrated' : 'uncalibrated') : 'no score';
    if (top) countUp($('v-score'), 100 * m, (x) => x.toFixed(1) + '%'); else $('v-score').textContent = '–';
    requestAnimationFrame(() => {
      $('v-meter').style.width = `${Math.round(100 * m)}%`;
      $('ring-fg').style.strokeDashoffset = String(RING * (1 - m));
    });
    v.hidden = false;
  };

  const renderProcessing = (resp) => {
    const imgs = resp.processing.images || {};
    $('proc-card').hidden = !imgs['crop.jpg'];
    if (!imgs['crop.jpg']) return;
    $('v-crop').src = imgs['crop.jpg'];
    [['v-gray', 'gray.png'], ['v-edges', 'edges.png'], ['v-contours', 'contours.png']].forEach(([id, k]) => {
      $(id).closest('figure').hidden = !imgs[k]; if (imgs[k]) $(id).src = imgs[k];
    });
    const m = resp.processing.measurements || {};
    $('measurements').replaceChildren(...Object.entries(m).flatMap(([k, v]) => [el('dt', k.replace(/_/g, ' ')), el('dd', String(v))]));
  };

  const renderRefs = (resp) => {
    const r = resp.references || {};
    $('ref-card').hidden = !(r.state === 'available' && r.items && r.items.length);
    if ($('ref-card').hidden) return;
    const ol = $('refs'); ol.replaceChildren();
    r.items.forEach((it, i) => {
      const li = el('li');
      li.appendChild(el('span', `${it.name} (training photo ${it.sample_key})`));
      li.appendChild(el('span', `similarity ${it.cosine_similarity.toFixed(3)}`, 'score'));
      if (r.agrees_with_best_guess && !r.agrees_with_best_guess[i]) li.appendChild(el('div', 'Differs from the best guess.', 'muted small'));
      ol.appendChild(li);
    });
    $('ref-note').textContent = 'Training photos are not shown (Stanford Cars is licensed for non-commercial research only).';
  };

  const CHIP = { exact_candidate: 'ok', ambiguous: 'partial', inadequate: 'partial', rejected: 'bad', comparison_only: 'info' };
  const renderVehicles = (resp) => {
    const veh = resp.vehicles;
    $('vehicles-card').hidden = !(veh && veh.length);
    if ($('vehicles-card').hidden) return;
    $('veh-sub').textContent = `${veh.length} vehicle${veh.length === 1 ? '' : 's'} identified (largest first, at most ${(READY && READY.features && READY.features.max_vehicles) || 6}). Select one to highlight its box.`;
    const grid = $('vehicles-grid'); grid.replaceChildren();
    veh.forEach((v, k) => {
      const b = el('button', null, 'veh' + (v.primary ? ' is-primary' : ''));
      b.type = 'button'; b.setAttribute('aria-pressed', 'false');
      const img = el('img'); img.alt = `Vehicle ${k + 1} crop`; img.loading = 'lazy'; if (v.crop_url) img.src = v.crop_url;
      const body = el('div');
      const top = v.top3 && v.top3[0];
      const name = el('strong'); name.appendChild(el('span', String(k + 1), 'n'));
      name.appendChild(document.createTextNode(v.decision_state === 'ambiguous' && v.supported_answer ? v.supported_answer : (top ? top.name : 'Vehicle')));
      body.appendChild(name);
      body.appendChild(el('small', `${top ? pct(top.score) + (v.calibrated ? ' calibrated' : ' uncalibrated') : ''} · ${v.coco_class} ${(100 * v.detector_score).toFixed(0)}% det${v.primary ? ' · primary' : ''}`));
      body.appendChild(el('span', VSHORT[v.decision_state] || v.decision_state, 'chip ' + (CHIP[v.decision_state] || 'info')));
      b.append(img, body);
      b.addEventListener('click', () => {
        const on = b.getAttribute('aria-pressed') !== 'true';
        grid.querySelectorAll('.veh').forEach(x => x.setAttribute('aria-pressed', 'false'));
        $('stage').querySelectorAll('.bbox').forEach(x => x.classList.remove('hl'));
        if (on) {
          b.setAttribute('aria-pressed', 'true');
          const box = $('stage').querySelector(`.bbox[data-index="${v.index}"]`);
          if (box) box.classList.add('hl');
          if (window.innerWidth < 960) $('stage').scrollIntoView({ behavior: reduced() ? 'auto' : 'smooth', block: 'center' });
        }
      });
      const item = el('div', null, 'veh-item'); item.setAttribute('role', 'listitem'); item.appendChild(b);
      grid.appendChild(item);
    });
  };

  // ---------------------------------------------------------------- section nav
  const NAV = Array.from(document.querySelectorAll('#section-nav a'));
  const syncNav = () => NAV.forEach(a => { a.hidden = $(a.dataset.for).hidden; });
  NAV.forEach(a => a.addEventListener('click', (e) => {
    e.preventDefault();
    $(a.dataset.for).scrollIntoView({ behavior: reduced() ? 'auto' : 'smooth', block: 'start' });
  }));
  // Active chip = the visible section whose top is closest above the nav line. The detection figure is sticky,
  // so its row is measured by the report grid instead of the figure itself.
  const anchorTop = (n) => (n.id === 'result' ? n.closest('.report') : n).getBoundingClientRect().top;
  let navTick = false;
  const syncActive = () => {
    navTick = false;
    if ($('results').hidden) return;
    let best = null, bestTop = -Infinity;
    NAV.forEach(a => {
      const n = $(a.dataset.for);
      if (n.hidden) return;
      const t = anchorTop(n);
      if (t <= 170 && t > bestTop) { best = a; bestTop = t; }
    });
    NAV.forEach(a => a.classList.toggle('active', a === best));
    if (best) {   // keep the active chip visible in the horizontally scrolling nav (phones)
      const nav = $('section-nav'), r = best.getBoundingClientRect(), nr = nav.getBoundingClientRect();
      if (r.left < nr.left || r.right > nr.right) nav.scrollLeft += r.left - nr.left - 20;
    }
  };
  window.addEventListener('scroll', () => { if (!navTick) { navTick = true; requestAnimationFrame(syncActive); } }, { passive: true });

  // ---------------------------------------------------------------- main render
  const render = (resp) => {
    current = resp; challenge = null; showAll = false;
    $('results').hidden = false;
    $('result').hidden = false;
    $('record-card').hidden = false;
    $('stage').classList.remove('scanning');
    const canCompare = !!(resp.prediction && resp.prediction.available);
    $('cmp-card').hidden = !canCompare; resetCompare();
    if (canCompare) loadTestTable();
    $('json').textContent = JSON.stringify(resp, null, 2);
    const det = resp.detection;
    const img = $('display');
    $('stage').querySelectorAll('.bbox').forEach(n => n.remove());
    img.onload = () => drawBoxes(resp);
    img.src = resp.processing.images['display.jpg'];
    const p = resp.prediction;
    if (resp.status === 'no_vehicle') {
      $('summary').textContent = 'No car, bus or truck found. Try a clearer photo with the whole vehicle visible.';
    } else if (p.available && p.top5.length) {
      const unver = ['rejected', 'inadequate'].includes(resp.passport && resp.passport.decision_state);
      $('summary').textContent = (unver ? 'Vehicle found; identity not verified' : 'Vehicle found') +
        (det.detector_score != null ? ` · detector confidence ${(100 * det.detector_score).toFixed(0)}%` : '');
    } else {
      $('summary').textContent = `Vehicle detected (detector score ${det.detector_score != null ? det.detector_score.toFixed(2) : '–'}). ${p.unavailable_reason || ''}`;
    }
    $('caption').textContent = det.classical_proposal
      ? (det.classical_proposal.fallback
          ? 'Classical mode: no contour box passed the size and shape filters, so the whole image was analysed. Thin boxes are YOLO detections.'
          : 'Classical mode: thick box from the contour proposal; thin boxes are YOLO detections.')
      : (resp.vehicles && resp.vehicles.length ? 'Numbered boxes: every vehicle identified (1 = primary, analysed in depth below). Thin unlabelled boxes: other detections.'
        : 'Thick box: the vehicle analysed (largest one found). Thin boxes: other vehicles.');
    const t = resp.timings;
    const facts = [
      ['Mode', resp.active_mode + (resp.active_mode === resp.production_mode ? ' (Passport production mode)' : ' (comparison mode)')],
      ['Detector', `${det.detector_version}, ${det.candidate_count} vehicle candidate(s), threshold ${det.threshold}`],
      ['Image', `${resp.input.width} x ${resp.input.height}` + (resp.input.resized_from ? ` (resized from ${resp.input.resized_from.join(' x ')})` : '')],
      ['Server time', `${t.total_ms} ms` + Object.entries(t).filter(([k]) => k !== 'total_ms').map(([k, v]) => `, ${k.replace('_ms', '')} ${v}`).join('')],
    ];
    $('facts').replaceChildren(...facts.flatMap(([k, v]) => [el('dt', k), el('dd', v)]));
    renderVerdict(resp); renderPrediction(resp); renderPassport(resp); renderRefs(resp); renderProcessing(resp); renderVehicles(resp);
    const chState = resp.challenge && resp.challenge.state;
    $('challenge-card').hidden = !(chState === 'not_requested' || chState === 'complete');
    $('ch-result').hidden = true; setStatus($('ch-status'), ''); $('run-challenge').disabled = false;
    if (chState === 'complete' && resp.challenge.cells) renderChallenge(resp.challenge);
    const xp = resp.explain || {};
    $('explain-card').hidden = !(xp.state === 'not_requested' && resp.prediction.available);
    $('xp-result').hidden = true; setStatus($('xp-status'), ''); $('run-explain').disabled = false;
    syncNav(); requestAnimationFrame(syncActive);
    reveal(['verdict', 'result', 'pred-card', 'passport-card', 'ref-card', 'vehicles-card', 'explain-card', 'challenge-card', 'proc-card', 'cmp-card', 'record-card']);
  };

  const showAnalysing = (f) => {
    hideResults();
    $('results').hidden = false;
    const v = $('verdict');
    v.hidden = false; v.classList.add('loading'); v.dataset.kind = 'info';
    $('v-chip').textContent = 'Analysing'; $('v-mode').textContent = MODE_NAMES[mode()] || '';
    $('v-title').textContent = ' '; $('v-sub').textContent = ' ';
    $('v-score').textContent = '…'; $('v-score-cap').textContent = 'working';
    $('v-meter').style.width = '0%'; $('ring-fg').style.strokeDashoffset = String(RING);
    $('result').hidden = false;
    $('summary').textContent = 'Detecting vehicles and extracting evidence…';
    $('caption').textContent = ''; $('facts').replaceChildren();
    const stage = $('stage'); stage.querySelectorAll('.bbox').forEach(n => n.remove());
    stage.classList.add('scanning');
    const img = $('display'); img.onload = null;
    const u = URL.createObjectURL(f); img.src = u; img.addEventListener('load', () => URL.revokeObjectURL(u), { once: true });
    syncNav();
  };

  // ---------------------------------------------------------------- single analysis
  const analyzeSingle = async (f) => {
    const my = ++generation;
    analysing = my;
    currentFile = f;
    analyze.disabled = true;
    const all = $('all-vehicles').checked && !$('all-vehicles').disabled && !$('all-wrap').hidden;
    setStatus(status, all ? 'Analyzing: detecting every vehicle, extracting features, classifying each one…'
      : 'Uploading and analyzing: decoding, detecting the vehicle, extracting features, classifying…', 'busy');
    showAnalysing(f);
    if (window.innerWidth < 960) $('verdict').scrollIntoView({ behavior: reduced() ? 'auto' : 'smooth', block: 'start' });
    const t0 = performance.now();
    try {
      const resp = await postPredict(f, mode(), all);
      if (my !== generation) return;
      if (resp.error) { setStatus(status, resp.error.message, 'error'); hideResults(); return; }
      const secs = (performance.now() - t0) / 1000;
      setStatus(status, `Done in ${secs.toFixed(1)} s.` + (resp.status === 'uncertain' ? ' Result is uncertain; see the Passport.' : ''));
      shownFile = f;
      render(resp);
      addHistory(f, resp, secs);
    } catch (e) {
      if (my !== generation) return;
      hideResults();
      setStatus(status, 'Network error: the server could not be reached. Check your connection and retry.', 'error');
    } finally {
      if (analysing === my) {
        analysing = 0;
        if (my !== generation && $('verdict').classList.contains('loading')) {   // superseded with nothing rendered
          hideResults(); setStatus(status, '');
        }
        showSelection();
      }
    }
  };

  form.addEventListener('submit', (ev) => {
    ev.preventDefault();
    if (intake === 'batch') { runBatch(); return; }
    if (currentFile) analyzeSingle(currentFile);
  });

  document.querySelectorAll('button.ex').forEach(b => b.addEventListener('click', async () => {
    try {
      const r = await fetch(`/static/examples/${b.dataset.ex}.jpg`);
      if (!r.ok) throw new Error('example not found');
      const f = new File([await r.blob()], `${b.dataset.ex}.jpg`, { type: 'image/jpeg' });
      if (intake === 'batch') { batchFiles = batchFiles.concat([f]); showSelection(); return; }
      currentFile = f; showSelection();
      analyzeSingle(f);
    } catch (e) { setStatus(status, 'Could not load the example photo. Choose your own photo instead.', 'error'); }
  }));

  // ---------------------------------------------------------------- batch
  let batchItems = [], batchRunning = false, batchStop = false, batchSeq = 0;
  let batchEpoch = 0;   // bumped by Clear: a run from an older epoch stops and never writes to the table again
  let openSeq = 0;      // latest batch-row click; an older click's server probe must not render over it
  const STATE_SHORT = { exact_candidate: 'Identified', ambiguous: 'Narrowed down', inadequate: 'Not enough evidence', rejected: 'Not verified',
    detection_failed: 'No vehicle', comparison_only: 'Comparison mode', unavailable: 'Detection only' };
  const itemState = (resp) => resp.status === 'no_vehicle' ? 'detection_failed' : ((resp.passport || {}).decision_state || 'unavailable');

  const renderBatch = () => {
    $('batch-card').hidden = !batchItems.length;
    const body = $('batch-rows'); body.replaceChildren();
    batchItems.forEach((it) => {
      const tr = el('tr', null, it.state === 'running' ? 'running' : '');
      tr.tabIndex = it.resp ? 0 : -1;
      const c0 = el('td'); const im = el('img'); im.alt = ''; im.src = it.thumb; c0.append(im, el('span', it.file.name)); tr.appendChild(c0);
      if (it.state === 'done') {
        const r = it.resp, top = r.prediction && r.prediction.available && r.prediction.top5[0];
        const st = itemState(r);
        tr.appendChild(el('td', top ? top.name : (r.status === 'no_vehicle' ? 'No vehicle found' : '–')));
        tr.appendChild(el('td', top ? pct(top.score) + (r.prediction.calibrated ? ' cal.' : '') : '–'));
        const c3 = el('td'); c3.appendChild(el('span', STATE_SHORT[st] || st, 'chip ' + (CHIP[st] || (st === 'detection_failed' ? 'bad' : 'info')))); tr.appendChild(c3);
        tr.appendChild(el('td', `${it.secs.toFixed(1)} s`));
        const open = () => openBatchItem(it);
        tr.addEventListener('click', open);
        tr.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); open(); } });
      } else if (it.state === 'error') {
        const td = el('td', it.error, 'row-err'); td.colSpan = 4; tr.appendChild(td);
      } else {
        const td = el('td', it.state === 'running' ? 'Analysing…' : 'Queued', 'muted'); td.colSpan = 4; tr.appendChild(td);
      }
      body.appendChild(tr);
    });
    const done = batchItems.filter(i => i.state === 'done' || i.state === 'error').length;
    $('batch-bar').style.width = batchItems.length ? `${(100 * done / batchItems.length).toFixed(1)}%` : '0%';
    $('batch-export').disabled = !batchItems.some(i => i.state === 'done');
  };

  const smallThumb = (f, w = 120) => new Promise((resolve) => {
    const u = URL.createObjectURL(f), im = new Image();
    im.onload = () => {
      try {
        const s = Math.min(1, w / im.naturalWidth), c = document.createElement('canvas');
        c.width = Math.max(1, Math.round(im.naturalWidth * s)); c.height = Math.max(1, Math.round(im.naturalHeight * s));
        c.getContext('2d').drawImage(im, 0, 0, c.width, c.height);
        resolve(c.toDataURL('image/jpeg', 0.72));
      } catch (e) { resolve(''); } finally { URL.revokeObjectURL(u); }
    };
    im.onerror = () => { URL.revokeObjectURL(u); resolve(''); };
    im.src = u;
  });

  const runBatch = async () => {
    if (batchRunning || !batchFiles.length) return;
    batchRunning = true; batchStop = false;
    const ep = batchEpoch;
    const cleared = () => ep !== batchEpoch;
    const finishCleared = () => { batchRunning = false; $('batch-stop').hidden = true; showSelection(); };
    const files = batchFiles; batchFiles = []; showSelection();
    analyze.disabled = true; $('batch-stop').hidden = false;
    setStatus($('batch-status'), 'Preparing thumbnails…', 'busy');
    const all = $('all-vehicles').checked && !$('all-vehicles').disabled && !$('all-wrap').hidden;
    const m = mode();
    const queue = [];
    for (const f of files) {
      const thumb = await smallThumb(f, 160);
      if (cleared()) { finishCleared(); return; }
      const it = { id: ++batchSeq, file: f, thumb, state: 'queued', mode: m, all };
      queue.push(it); batchItems.push(it);
    }
    renderBatch();
    $('batch-card').scrollIntoView({ behavior: reduced() ? 'auto' : 'smooth', block: 'start' });
    let k = 0;
    for (const it of queue) {
      if (batchStop || cleared()) break;
      k++;
      it.state = 'running'; renderBatch();
      setStatus($('batch-status'), `Analysing ${k} of ${queue.length}: ${it.file.name}`, 'busy');
      const t0 = performance.now();
      try {
        let resp = await postPredict(it.file, it.mode, it.all);
        if (resp.error && resp.error.code === 'busy') { await new Promise(r => setTimeout(r, 2500)); resp = await postPredict(it.file, it.mode, it.all); }
        it.secs = (performance.now() - t0) / 1000;
        if (resp.error) { it.state = 'error'; it.error = resp.error.message; }
        else { it.state = 'done'; it.resp = resp; it.t = Date.now(); addHistory(it.file, resp, it.secs, it.thumb); }
      } catch (e) { it.state = 'error'; it.error = 'Network error; the server could not be reached.'; }
      if (cleared()) break;
      renderBatch();
    }
    if (cleared()) { finishCleared(); return; }
    queue.filter(i => i.state === 'queued' || i.state === 'running').forEach(i => { i.state = 'error'; i.error = 'Stopped before analysis.'; });
    batchRunning = false;
    $('batch-stop').hidden = true;
    renderBatch(); showSelection();
    const ok = batchItems.filter(i => i.state === 'done').length;
    setStatus($('batch-status'), `${ok} of ${batchItems.length} analysed. Select a row to open its full report, or export the table as CSV.`);
  };
  $('batch-stop').addEventListener('click', () => { batchStop = true; setStatus($('batch-status'), 'Stopping after the current photo…', 'busy'); });
  $('batch-clear').addEventListener('click', () => {
    batchEpoch++; openSeq++;
    if (batchRunning) batchStop = true;
    batchItems = []; renderBatch(); setStatus($('batch-status'), '');
  });

  const stillOnServer = async (resp) => {
    const u = resp && resp.processing && resp.processing.images && resp.processing.images['display.jpg'];
    if (!u) return false;
    try { const r = await fetch(u, { cache: 'no-store' }); return r.ok; } catch (e) { return false; }
  };
  const openBatchItem = async (it) => {
    const my = ++openSeq, gen = generation;
    document.querySelectorAll('#batch-rows tr').forEach(r => r.classList.remove('open'));
    const row = Array.from($('batch-rows').children)[batchItems.indexOf(it)];
    if (row) row.classList.add('open');
    const fresh = !!it.resp && Date.now() - it.t < 14 * 60 * 1000 && await stillOnServer(it.resp);
    if (my !== openSeq || gen !== generation) return;   // a newer click, analysis or reset happened meanwhile
    if (fresh) {
      generation++;
      shownFile = it.file;
      render(it.resp);
      setStatus(status, `Showing ${it.file.name} from the batch.`);
      $('verdict').scrollIntoView({ behavior: reduced() ? 'auto' : 'smooth', block: 'start' });
    } else {
      setStatus(status, `The stored result for ${it.file.name} is no longer on the server; analysing it again.`, 'busy');
      analyzeSingle(it.file);
    }
  };

  const csvCell = (v) => {
    let s = v == null ? '' : String(v);
    if (typeof v === 'string' && /^[=+\-@\t\r]/.test(s)) s = "'" + s;   // neutralise formula injection (Excel, Sheets)
    return /[",\r\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
  };
  $('batch-export').addEventListener('click', () => {
    const head = ['file', 'mode', 'status', 'decision', 'top1', 'make', 'model', 'year', 'score', 'calibrated', 'candidate_count',
      'detector_score', 'vehicles_identified', 'server_ms', 'client_s', 'request_id', 'bundle_id', 'error'];
    const lines = [head.join(',')];
    batchItems.forEach(it => {
      const r = it.resp || {}, p = r.prediction || {}, top = p.available && p.top5 && p.top5[0], pp = r.passport || {};
      lines.push([it.file.name, it.mode, it.state === 'done' ? r.status : 'error', it.state === 'done' ? itemState(r) : '',
        top ? top.name : '', top ? top.make : '', top ? top.model : '', top ? top.year : '', top ? top.score.toFixed(6) : '',
        top ? !!p.calibrated : '', pp.candidate_count != null ? pp.candidate_count : '',
        r.detection && r.detection.detector_score != null ? r.detection.detector_score.toFixed(4) : '',
        r.vehicles ? r.vehicles.length : '', r.timings ? r.timings.total_ms : '', it.secs != null ? it.secs.toFixed(2) : '',
        r.request_id || '', (r.provenance || {}).bundle_id || '', it.error || ''].map(csvCell).join(','));
    });
    const blob = new Blob([lines.join('\r\n') + '\r\n'], { type: 'text/csv' });
    const a = el('a'); a.href = URL.createObjectURL(blob);
    a.download = `semevia_batch_${new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-')}.csv`;
    document.body.appendChild(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  });

  // ---------------------------------------------------------------- history (this browser only)
  const HKEY = 'semevia.history.v1';
  const loadHistory = () => { const x = store.get(HKEY, []); return Array.isArray(x) ? x.filter(e => e && typeof e === 'object') : []; };
  const addHistory = async (f, resp, secs, thumbData) => {
    const p = resp.prediction || {}, top = p.available && p.top5 && p.top5[0];
    const entry = { t: Date.now(), file: f.name, mode: resp.active_mode, state: itemState(resp), name: top ? top.name : null,
      score: top ? top.score : null, calibrated: !!p.calibrated, secs: Math.round(secs * 10) / 10,
      vehicles: resp.vehicles ? resp.vehicles.length : null, bundle: (resp.provenance || {}).bundle_id || null,
      thumb: thumbData || await smallThumb(f) };
    const list = loadHistory();
    list.unshift(entry);
    let kept = list.slice(0, 20);
    while (kept.length && !store.set(HKEY, kept)) kept = kept.slice(0, -1);   // quota: drop the oldest
    renderHistory();
  };
  const renderHistory = () => {
    const list = loadHistory();
    $('history-count').hidden = !list.length; $('history-count').textContent = String(list.length);
    $('history-empty').hidden = !!list.length;
    $('history-clear').disabled = !list.length;
    const ol = $('history-list'); ol.replaceChildren();
    list.forEach((h) => {
      const li = el('li'), b = el('button', null, 'h-row'); b.type = 'button'; b.setAttribute('aria-expanded', 'false');
      if (h.thumb) { const i = el('img'); i.alt = ''; i.src = h.thumb; b.appendChild(i); } else b.appendChild(el('span', null, 'ph'));
      const d = el('div');
      d.appendChild(el('strong', h.state === 'detection_failed' ? 'No vehicle found' : (h.name || 'No answer')));
      d.appendChild(el('small', `${h.score != null ? pct(h.score) + ' · ' : ''}${STATE_SHORT[h.state] || h.state} · ${new Date(h.t).toLocaleString()}`));
      b.appendChild(d);
      const det = el('div', null, 'h-detail'); det.hidden = true;
      const dl = el('dl', null, 'facts');
      [['File', h.file], ['Model', MODE_NAMES[h.mode] || h.mode], ['Decision', STATE_SHORT[h.state] || h.state],
       ['Score', h.score != null ? pct(h.score) + (h.calibrated ? ' (calibrated)' : ' (uncalibrated)') : '–'],
       ['Vehicles', h.vehicles != null ? String(h.vehicles) : 'primary only'], ['Time', `${h.secs} s`], ['Bundle', h.bundle || '–']]
        .forEach(([k, v]) => dl.append(el('dt', k), el('dd', v)));
      det.appendChild(dl);
      det.appendChild(el('p', 'Only this summary is stored; the photo itself is not kept. Upload it again for the full report.', 'fineprint'));
      b.addEventListener('click', () => { const open = det.hidden; det.hidden = !open; b.setAttribute('aria-expanded', String(open)); });
      li.append(b, det); ol.appendChild(li);
    });
  };
  $('history-btn').addEventListener('click', () => { renderHistory(); $('history-dialog').showModal(); });
  $('history-clear').addEventListener('click', () => { store.del(HKEY); renderHistory(); });
  // Every close path goes through closeDialog, so cleanup (stopping the camera) never depends on the 'close' event alone.
  const onClose = new Map();
  const closeDialog = (d) => { const f = onClose.get(d); if (f) f(); if (d.open) d.close(); };
  document.querySelectorAll('dialog').forEach(d => {
    d.addEventListener('cancel', () => { const f = onClose.get(d); if (f) f(); });   // Esc
    d.addEventListener('close', () => { const f = onClose.get(d); if (f) f(); });
  });
  document.querySelectorAll('dialog [data-close]').forEach(b => b.addEventListener('click', () => closeDialog(b.closest('dialog'))));
  document.querySelectorAll('dialog').forEach(d => d.addEventListener('click', (e) => {
    if (e.target !== d) return;
    const r = d.getBoundingClientRect();
    if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) closeDialog(d);
  }));
  renderHistory();

  // ---------------------------------------------------------------- camera
  let camStream = null, camFacing = 'environment', camSeq = 0;
  const camSupported = !!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia);
  $('camera-btn').hidden = !camSupported;
  const stopCam = () => {
    camSeq++;   // invalidates any getUserMedia still pending
    if (camStream) { camStream.getTracks().forEach(t => t.stop()); camStream = null; }
    $('camera-video').srcObject = null;
  };
  const startCam = async () => {
    stopCam();
    const my = camSeq;
    $('camera-capture').disabled = true;
    setStatus($('camera-status'), 'Starting the camera…', 'busy');
    try {
      const s = await navigator.mediaDevices.getUserMedia({ video: { facingMode: camFacing, width: { ideal: 1920 }, height: { ideal: 1440 } }, audio: false });
      if (my !== camSeq || !$('camera-dialog').open) { s.getTracks().forEach(t => t.stop()); return; }
      camStream = s;
      const v = $('camera-video'); v.srcObject = camStream; await v.play();
      if (my !== camSeq) return;
      setStatus($('camera-status'), 'Frame the whole vehicle, then capture.');
      $('camera-capture').disabled = false;
      const devs = await navigator.mediaDevices.enumerateDevices();
      $('camera-switch').hidden = devs.filter(d => d.kind === 'videoinput').length < 2;
    } catch (e) {
      if (my !== camSeq) return;
      if (camStream) { camStream.getTracks().forEach(t => t.stop()); camStream = null; }   // failed after the device opened
      const msg = e && e.name === 'NotAllowedError' ? 'Camera permission was denied. Allow it in the browser, or choose a photo instead.'
        : e && e.name === 'NotFoundError' ? 'No camera was found on this device.' : 'The camera could not be started. Choose a photo instead.';
      setStatus($('camera-status'), msg, 'error');
    }
  };
  $('camera-btn').addEventListener('click', () => { $('camera-dialog').showModal(); startCam(); });
  $('camera-switch').addEventListener('click', () => { camFacing = camFacing === 'environment' ? 'user' : 'environment'; startCam(); });
  onClose.set($('camera-dialog'), stopCam);
  $('camera-capture').addEventListener('click', () => {
    const v = $('camera-video');
    if (!v.videoWidth) return;
    const c = document.createElement('canvas'); c.width = v.videoWidth; c.height = v.videoHeight;
    c.getContext('2d').drawImage(v, 0, 0);
    c.toBlob((blob) => {
      if (!blob) { setStatus($('camera-status'), 'Capture failed. Try again.', 'error'); return; }
      const f = new File([blob], `camera_${Date.now()}.jpg`, { type: 'image/jpeg' });
      closeDialog($('camera-dialog'));
      if (intake === 'batch') { batchFiles = batchFiles.concat([f]); showSelection(); return; }
      currentFile = f; showSelection(); analyzeSingle(f);
    }, 'image/jpeg', 0.92);
  });

  // ---------------------------------------------------------------- model comparison
  let cmpTestLoaded = false;
  const loadTestTable = async () => {
    if (cmpTestLoaded) return;
    try {
      const b = await (await fetch('/benchmarks')).json();
      const rep = b.reports[`e2e_test_${b.bundle_id}.json`];
      if (!rep) { $('cmp-test').replaceChildren(); $('cmp-test-cap').textContent = 'Official test results are not available for this build.'; return; }
      $('cmp-test-cap').textContent = `Official test set (${rep.population.count.toLocaleString('en')} unseen images)`;
      $('cmp-test').replaceChildren(...['classical', 'deep', 'hybrid'].filter(m => rep.modes[m]).map(m => {
        const r = rep.modes[m], tr = el('tr');
        [MODE_NAMES[m], pct(r.end_to_end_top1.value), pct(r.end_to_end_top5.value),
         r.localization.mean_iou_valid_selected.value.toFixed(3), r.fine_grained_ap.AP50.toFixed(3)].forEach(v => tr.appendChild(el('td', v)));
        return tr;
      }));
      cmpTestLoaded = true;
    } catch (e) { $('cmp-test-cap').textContent = 'Could not load the saved test results.'; }
  };
  const resetCompare = () => {
    const tr = el('tr'), td = el('td', 'Not run yet.', 'muted'); td.colSpan = 5; tr.appendChild(td);
    $('cmp-rows').replaceChildren(tr);
    setStatus($('cmp-status'), '');
  };
  $('run-compare').addEventListener('click', async () => {
    const f = shownFile;
    if (!f) { setStatus($('cmp-status'), 'The photo for this result is not available in this page any more. Analyse it again to compare.', 'error'); return; }
    const my = generation, btn = $('run-compare');
    btn.disabled = true;
    const rows = [];
    try {
      for (const m of ['classical', 'deep', 'hybrid']) {
        setStatus($('cmp-status'), `Running ${MODE_NAMES[m]}…`, 'busy');
        const t0 = performance.now();
        const r = await postPredict(f, m, false);
        if (my !== generation) return;
        const tr = el('tr', null, current && current.active_mode === m ? 'active' : '');
        const p = r.prediction || {}, cp = r.detection && r.detection.classical_proposal;
        const top = p.available && p.top5 && p.top5.length ? p.top5[0] : null;
        const st = r.passport && r.passport.decision_state;
        const answer = r.error ? r.error.message : !top ? 'No vehicle found' : top.name + (['rejected', 'inadequate'].includes(st) ? ' (not verified)' : '');
        const region = m === 'classical' ? (cp && cp.fallback ? 'whole image (no contour box)' : 'contour proposal')
          : (r.detection && r.detection.selected_box ? 'YOLO11n box' : 'none');
        [MODE_NAMES[m], answer, top ? pct(top.score) + (p.calibrated ? ' cal.' : '') : '–', region,
         `${((performance.now() - t0) / 1000).toFixed(1)} s`].forEach(v => tr.appendChild(el('td', v)));
        rows.push(tr);
        $('cmp-rows').replaceChildren(...rows);
      }
      setStatus($('cmp-status'), 'Done. The highlighted row is the model shown above.');
    } catch (e) {
      if (my === generation) setStatus($('cmp-status'), 'Network error while comparing. Retry.', 'error');
    } finally { btn.disabled = false; }
  });

  // ---------------------------------------------------------------- explainability (Grad-CAM)
  const syncWipe = () => {
    const w = +$('xp-wipe').value;
    $('xp-heat').style.clipPath = `inset(0 ${100 - w}% 0 0)`;
    $('xp-divider').style.left = `${w}%`;
    $('xp-divider').hidden = w >= 100 || w <= 0;
    $('xp-wipe-out').textContent = `${w}%`;
  };
  $('xp-opacity').addEventListener('input', () => { const o = +$('xp-opacity').value; $('xp-heat').style.opacity = String(o / 100); $('xp-op-out').textContent = `${o}%`; });
  $('xp-wipe').addEventListener('input', syncWipe);
  const XP_REASON = { expired: 'This result has expired on the server. Analyse the photo again.', busy: 'The server is busy. Retry in a few seconds.',
    not_ready: 'Recognition is not available right now.' };
  $('run-explain').addEventListener('click', async () => {
    if (!current || explainBusy) return;
    const my = generation, rid = current.request_id;
    explainBusy = true; $('run-explain').disabled = true;
    setStatus($('xp-status'), 'Back-propagating the top answer through the network(s)…', 'busy');
    try {
      const r = await fetch('/explain', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ request_id: rid }) });
      const x = await r.json();
      if (my !== generation || !current || current.request_id !== rid) return;
      if (x.state !== 'complete') { setStatus($('xp-status'), XP_REASON[x.reason] || x.message || 'The heat map is not available for this result.', 'error'); return; }
      setStatus($('xp-status'), `Computed in ${(x.duration_ms / 1000).toFixed(1)} s.`);
      $('xp-base').src = current.processing.images['crop.jpg'];
      $('xp-heat').src = x.heat_url;
      $('xp-class').textContent = `Evidence for: ${x.class && x.class.name ? x.class.name : 'the top answer'} (${MODE_NAMES[x.mode] || x.mode} model)`;
      $('xp-opacity').value = 85; $('xp-heat').style.opacity = '0.85'; $('xp-op-out').textContent = '85%';
      $('xp-wipe').value = 100; syncWipe();
      const sh = $('xp-members'); sh.replaceChildren();
      const mem = x.members || [];
      if (mem.length > 1) {
        sh.appendChild(el('p', 'Share of the class score per network', 'eyebrow'));
        mem.forEach(m => {
          const row = el('div', null, 'share');
          row.append(el('span', ARCH[m.arch] || m.arch), el('b', pct(m.share)));
          const bar = el('div', null, 'bar'), fill = el('span'); bar.appendChild(fill); row.appendChild(bar);
          sh.appendChild(row);
          requestAnimationFrame(() => { fill.style.width = `${(100 * m.share).toFixed(1)}%`; });
        });
      } else if (mem.length === 1) {
        sh.appendChild(el('p', `Network: ${ARCH[mem[0].arch] || mem[0].arch}`, 'muted small'));
      }
      $('xp-note').textContent = x.note || '';
      $('xp-result').hidden = false;
    } catch (e) {
      if (my === generation) setStatus($('xp-status'), 'Network error while computing the heat map. Retry.', 'error');
    } finally {
      explainBusy = false; if (my === generation) $('run-explain').disabled = false;
    }
  });

  // ---------------------------------------------------------------- Evidence Challenge
  const selectCell = (idx) => {
    const c = challenge;
    document.querySelectorAll('#ch-buttons button').forEach((b, i) => b.setAttribute('aria-pressed', String(i === idx)));
    document.querySelectorAll('#ch-overlay .ch-cell').forEach((d, i) => d.classList.toggle('sel', i === idx));
    $('ch-img').src = idx == null ? current.processing.images['crop.jpg'] : c.cells[idx].image_url;
    $('ch-img').alt = idx == null ? 'Original crop' : `Crop with the ${c.cells[idx].label} region blurred`;
  };
  const renderChallenge = (c) => {
    challenge = c;
    $('ch-result').hidden = false;
    $('ch-pair').textContent = `Fixed pair: A = ${c.class_a_entry}, B = ${c.class_b_entry}. Original margin m0 = ${c.m0.toFixed(3)} logits` + (c.small_margin ? ' (very small; treat changes with caution).' : '.');
    $('ch-summary').textContent = c.summary;
    const [cw, ch] = [current.processing.crop_bounds[2] - current.processing.crop_bounds[0], current.processing.crop_bounds[3] - current.processing.crop_bounds[1]];
    const ov = $('ch-overlay'); ov.replaceChildren();
    const btns = $('ch-buttons'); btns.replaceChildren();
    const rows = $('ch-rows'); rows.replaceChildren();
    c.cells.forEach((cell, i) => {
      const [l, t, r, b] = cell.bounds;
      const d = el('div', null, 'ch-cell');
      Object.assign(d.style, { left: (100 * l / cw) + '%', top: (100 * t / ch) + '%', width: (100 * (r - l) / cw) + '%', height: (100 * (b - t) / ch) + '%' });
      ov.appendChild(d);
      const sign = cell.delta > 0 ? '+' : '';
      const btn = el('button'); btn.type = 'button';
      btn.setAttribute('aria-label', `${cell.label}: margin change ${sign}${cell.delta.toFixed(3)}`);
      btn.appendChild(el('span', cell.label)); btn.appendChild(el('br'));
      btn.appendChild(el('span', `${sign}${cell.delta.toFixed(2)}`, cell.delta > 0 ? 'pos' : (cell.delta < 0 ? 'neg' : '')));
      btn.addEventListener('click', () => selectCell(i));
      btns.appendChild(btn);
      const tr = el('tr');
      [cell.label, cell.m_r.toFixed(3), `${sign}${cell.delta.toFixed(3)}`, `${cell.new_top1_entry.name} (${pct(cell.new_top1_prob)})`].forEach(v => tr.appendChild(el('td', v)));
      rows.appendChild(tr);
    });
    $('ch-label').textContent = `${c.label}. Computed in ${c.duration_ms} ms with the active ${c.mode} model.`;
    selectCell(c.selected_cell);
  };
  $('ch-restore').addEventListener('click', () => selectCell(null));
  $('run-challenge').addEventListener('click', async () => {
    if (!current || challengeBusy) return;
    const my = generation, rid = current.request_id;
    challengeBusy = true; $('run-challenge').disabled = true;
    setStatus($('ch-status'), 'Running six blurred-region variants through the same model…', 'busy');
    try {
      const r = await fetch('/challenge', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ request_id: rid }) });
      const c = await r.json();
      if (my !== generation || !current || current.request_id !== rid) return;
      if (c.state !== 'complete') { setStatus($('ch-status'), (c.message || `Challenge ${c.state}: ${c.reason}`) + ' The original result above is unchanged.', 'error'); return; }
      setStatus($('ch-status'), '');
      current.challenge = Object.assign({}, c);
      renderChallenge(c);
    } catch (e) {
      if (my === generation) setStatus($('ch-status'), 'Network error during the challenge. The original result above is unchanged.', 'error');
    } finally {
      challengeBusy = false; if (my === generation) $('run-challenge').disabled = false;
    }
  });

  // ---------------------------------------------------------------- Passport export (client-side snapshot)
  $('download').addEventListener('click', () => {
    if (!current) return;
    const snap = JSON.parse(JSON.stringify(current));
    snap.updated_at = new Date().toISOString();
    snap.export_note = 'SEMEVIA Passport: reproducibility record, not a signed certificate. Contains hashes and coordinates, not image pixels.';
    if (snap.processing) delete snap.processing.images;
    (snap.vehicles || []).forEach(v => { delete v.crop_url; });
    const blob = new Blob([JSON.stringify(snap, null, 2)], { type: 'application/json' });
    const a = el('a'); a.href = URL.createObjectURL(blob); a.download = `semevia_passport_${snap.request_id}.json`;
    document.body.appendChild(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  });

  showSelection();
})();
