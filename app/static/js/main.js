/* ================================================================
   PrémaIA — JavaScript principal
   ================================================================ */

// Animations d'entrée au scroll
document.addEventListener('DOMContentLoaded', () => {

  // Intersection observer pour animations
  const observer = new IntersectionObserver((entries) => {
    entries.forEach(entry => {
      if (entry.isIntersecting) {
        entry.target.style.opacity = '1';
        entry.target.style.transform = 'translateY(0)';
      }
    });
  }, { threshold: 0.1 });

  // Animer les cartes
  document.querySelectorAll('.stat-card, .feature-card, .eval-card, .detail-card').forEach(el => {
    el.style.opacity = '0';
    el.style.transform = 'translateY(20px)';
    el.style.transition = 'opacity 0.5s ease, transform 0.5s ease';
    observer.observe(el);
  });

  // Animer les barres d'evaluation après un court délai
  setTimeout(() => {
    document.querySelectorAll('.eval-bar').forEach(bar => {
      // La largeur est déjà fixée dans le style inline, on la réapplique via animation
      const target = bar.style.width;
      bar.style.width = '0';
      requestAnimationFrame(() => {
        setTimeout(() => { bar.style.width = target; }, 50);
      });
    });
  }, 300);

});
