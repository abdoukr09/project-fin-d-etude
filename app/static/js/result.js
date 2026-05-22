/* ================================================================
   PrémaIA — Result page JavaScript
   Anime la jauge de probabilité et les dots des voisins
   ================================================================ */

document.addEventListener('DOMContentLoaded', () => {

  // ── Jauge de probabilité ──────────────────────────────────────
  const fill = document.querySelector('.prob-fill');
  if (fill) {
    const targetWidth = fill.style.width;   // set by Jinja
    fill.style.width = '0%';
    requestAnimationFrame(() => {
      setTimeout(() => {
        fill.style.width = targetWidth;
      }, 200);
    });
  }

  // ── Animation séquentielle des dots ──────────────────────────
  const dots = document.querySelectorAll('.neighbors-dots .dot');
  dots.forEach((dot, i) => {
    dot.style.animationDelay = `${i * 80}ms`;
  });

  // ── Scroll to result card ─────────────────────────────────────
  const resultCard = document.querySelector('.result-main-card');
  if (resultCard) {
    resultCard.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }

});
