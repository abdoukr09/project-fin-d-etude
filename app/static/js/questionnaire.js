/* ================================================================
   PrémaIA — Questionnaire JavaScript
   ================================================================ */

document.addEventListener('DOMContentLoaded', () => {

  // ── Toggle switches ───────────────────────────────────────────
  // Chaque toggle doit envoyer 1 si coché, sinon le champ hidden envoie 0
  document.querySelectorAll('.toggle-input').forEach(input => {
    const card = input.closest('.toggle-card');

    input.addEventListener('change', () => {
      const hidden = card.querySelector('.hidden-val');
      if (hidden) {
        hidden.disabled = input.checked;
      }
      if (input.checked) {
        card.classList.add('active');
      } else {
        card.classList.remove('active');
      }
    });

    // Init
    const hidden = card.querySelector('.hidden-val');
    if (hidden) hidden.disabled = input.checked;
  });

  // ── IMC radio → champs cachés ─────────────────────────────────
  const imcRadios = document.querySelectorAll('.imc-radio');
  const imcFields = {
    'insuff'  : { insuff: 1, normal: 0, obesite: 0 },
    'normal'  : { insuff: 0, normal: 1, obesite: 0 },
    'obesite' : { insuff: 0, normal: 0, obesite: 1 },
  };

  function updateIMC(val) {
    const mapping = imcFields[val] || imcFields['normal'];
    document.getElementById('IMCinsuffisant').value = mapping.insuff;
    document.getElementById('IMCnormal').value      = mapping.normal;
    document.getElementById('IMCobesite').value     = mapping.obesite;
  }

  imcRadios.forEach(radio => {
    radio.addEventListener('change', () => updateIMC(radio.value));
  });

  // Init IMC
  const checkedIMC = document.querySelector('.imc-radio:checked');
  if (checkedIMC) updateIMC(checkedIMC.value);

  // ── Âge → calcul automatique des 3 tranches d'âge ───────────
  // Ces champs sont en LECTURE SEULE — calculés depuis l'âge saisi
  function updateAgeBadge(age) {
    const hiddenMoins20 = document.getElementById('AgeMoins20ans');
    const hiddenPlus35  = document.getElementById('AgePlus35ans');
    const badgeMoins20  = document.getElementById('badge-AgeMoins20ans');
    const badgeNormal   = document.getElementById('badge-AgeNormal');
    const badgePlus35   = document.getElementById('badge-AgePlus35ans');
    const cardMoins20   = document.getElementById('card-AgeMoins20ans');
    const cardNormal    = document.getElementById('card-AgeNormal');
    const cardPlus35    = document.getElementById('card-AgePlus35ans');
    const hintNormal    = document.getElementById('hint-AgeNormal');

    if (!hiddenMoins20 || !hiddenPlus35) return;

    if (isNaN(age)) {
      // Âge non saisi → tout reset
      hiddenMoins20.value = 0;
      hiddenPlus35.value  = 0;
      if (badgeMoins20) { badgeMoins20.textContent = 'NON'; badgeMoins20.className = 'age-badge age-badge--non'; }
      if (badgeNormal)  { badgeNormal.textContent  = 'NON'; badgeNormal.className  = 'age-badge age-badge--non'; }
      if (badgePlus35)  { badgePlus35.textContent  = 'NON'; badgePlus35.className  = 'age-badge age-badge--non'; }
      if (cardMoins20)  cardMoins20.classList.remove('active');
      if (cardNormal)   cardNormal.classList.remove('active');
      if (cardPlus35)   cardPlus35.classList.remove('active');
      return;
    }

    // — Âge < 20 ans
    const isMoins20 = age < 20;
    hiddenMoins20.value = isMoins20 ? 1 : 0;
    if (badgeMoins20) {
      badgeMoins20.textContent = isMoins20 ? 'OUI' : 'NON';
      badgeMoins20.className   = isMoins20 ? 'age-badge age-badge--oui' : 'age-badge age-badge--non';
    }
    if (cardMoins20) cardMoins20.classList.toggle('active', isMoins20);

    // — 20 ≤ Âge ≤ 35 (tranche normale — affichage uniquement)
    const isNormalAge = age >= 20 && age <= 35;
    if (badgeNormal) {
      badgeNormal.textContent = isNormalAge ? 'OUI' : 'NON';
      badgeNormal.className   = isNormalAge ? 'age-badge age-badge--normal' : 'age-badge age-badge--non';
    }
    if (cardNormal) cardNormal.classList.toggle('active-normal', isNormalAge);
    if (hintNormal) hintNormal.textContent = isNormalAge
      ? `Tranche normale — ${age} ans`
      : 'Tranche d\'âge normale';

    // — Âge > 35 ans
    const isPlus35 = age > 35;
    hiddenPlus35.value = isPlus35 ? 1 : 0;
    if (badgePlus35) {
      badgePlus35.textContent = isPlus35 ? 'OUI' : 'NON';
      badgePlus35.className   = isPlus35 ? 'age-badge age-badge--oui' : 'age-badge age-badge--non';
    }
    if (cardPlus35) cardPlus35.classList.toggle('active', isPlus35);
  }

  const ageInput = document.getElementById('Age');
  if (ageInput) {
    // Mise à jour en temps réel à chaque frappe
    ageInput.addEventListener('input', () => {
      const age = parseInt(ageInput.value, 10);
      updateAgeBadge(age);
    });

    // Init au chargement de la page avec la valeur par défaut (28)
    updateAgeBadge(parseInt(ageInput.value, 10));
  }

  // ── Lc (Longueur du Col) → calcul automatique des 3 tranches ───
  function updateLcBadge(lc) {
    const hiddenLcModel = document.getElementById('longeurecol');

    const badgeMoins20 = document.getElementById('badge-LcMoins20');
    const badgeMoyen   = document.getElementById('badge-LcMoyen');
    const badgePlus30  = document.getElementById('badge-LcPlus30');

    const cardMoins20 = document.getElementById('card-LcMoins20');
    const cardMoyen   = document.getElementById('card-LcMoyen');
    const cardPlus30  = document.getElementById('card-LcPlus30');

    if (isNaN(lc)) {
      if (hiddenLcModel) hiddenLcModel.value = 0;
      if (badgeMoins20) { badgeMoins20.textContent = 'NON'; badgeMoins20.className = 'age-badge age-badge--non'; }
      if (badgeMoyen)   { badgeMoyen.textContent   = 'NON'; badgeMoyen.className   = 'age-badge age-badge--non'; }
      if (badgePlus30)  { badgePlus30.textContent  = 'NON'; badgePlus30.className  = 'age-badge age-badge--non'; }
      if (cardMoins20)  cardMoins20.classList.remove('active');
      if (cardMoyen)    cardMoyen.classList.remove('active-normal');
      if (cardPlus30)   cardPlus30.classList.remove('active-normal', 'active');
      return;
    }

    // Le modèle k-NN utilise `longeurecol` avec une coupure à 25 mm.
    // longeurecol = 0 s'il est court (<25mm), = 1 s'il est normal (>=25mm)
    if (hiddenLcModel) {
      hiddenLcModel.value = (lc >= 25) ? 1 : 0;
    }

    // Lc < 20
    const isMoins20 = lc < 20;
    if (badgeMoins20) {
      badgeMoins20.textContent = isMoins20 ? 'OUI' : 'NON';
      badgeMoins20.className   = isMoins20 ? 'age-badge age-badge--oui' : 'age-badge age-badge--non';
      
      // Nettoyage des styles manuels rouges ajoutés précédemment
      badgeMoins20.style.backgroundColor = ''; 
      badgeMoins20.style.borderColor = '';
      badgeMoins20.style.color = '';
      badgeMoins20.style.boxShadow = '';
    }
    if (cardMoins20) {
      cardMoins20.classList.toggle('active', isMoins20);
      cardMoins20.classList.remove('active-normal');
      cardMoins20.style.borderColor = '';
    }

    // 20 <= Lc <= 30 (VERT)
    const isMoyen = lc >= 20 && lc <= 30;
    if (badgeMoyen) {
      badgeMoyen.textContent = isMoyen ? 'OUI' : 'NON';
      badgeMoyen.className   = isMoyen ? 'age-badge age-badge--oui' : 'age-badge age-badge--non';
    }
    if (cardMoyen) {
      cardMoyen.classList.toggle('active', isMoyen);
      cardMoyen.classList.remove('active-normal');
    }

    // Lc > 30 (VERT)
    const isPlus30 = lc > 30;
    if (badgePlus30) {
      badgePlus30.textContent = isPlus30 ? 'OUI' : 'NON';
      badgePlus30.className   = isPlus30 ? 'age-badge age-badge--oui' : 'age-badge age-badge--non';
    }
    if (cardPlus30) {
      cardPlus30.classList.toggle('active', isPlus30);
      cardPlus30.classList.remove('active-normal');
    }
  }

  const lcInput = document.getElementById('Lc');
  if (lcInput) {
    lcInput.addEventListener('input', () => {
      const lcVal = parseFloat(lcInput.value);
      updateLcBadge(lcVal);
    });
    updateLcBadge(parseFloat(lcInput.value));
  }

  // ── Spinner submit ────────────────────────────────────────────
  const form    = document.getElementById('diagForm');
  const btn     = document.getElementById('submitBtn');
  const spinner = document.getElementById('spinner');

  if (form && btn) {
    form.addEventListener('submit', () => {
      btn.disabled = true;
      if (spinner) spinner.classList.remove('hidden');
      const text = btn.querySelector('.btn-text');
      if (text) text.textContent = 'Analyse en cours…';
    });
  }

  // ── Validation rapide ─────────────────────────────────────────
  if (form) {
    form.addEventListener('submit', (e) => {
      const age = parseFloat(document.getElementById('Age')?.value);
      let valid = true;

      if (isNaN(age) || age < 10 || age > 70) {
        alert('Veuillez saisir un âge valide (10–70 ans).');
        valid = false;
      }

      if (!valid) {
        e.preventDefault();
        if (btn) btn.disabled = false;
        if (spinner) spinner.classList.add('hidden');
      }
    });
  }

});
