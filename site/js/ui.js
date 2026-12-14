(function () {
  "use strict";
  // Reading progress bar
  var bar = document.getElementById("progress-bar");
  function onScroll() {
    var h = document.documentElement;
    var max = h.scrollHeight - h.clientHeight;
    if (bar) bar.style.width = (max > 0 ? (100 * h.scrollTop / max) : 0).toFixed(1) + "%";
  }
  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();

  // Active section in the nav
  var links = Array.prototype.slice.call(document.querySelectorAll(".nav ul a[href^='#']"));
  var secs = links.map(function (a) { return document.querySelector(a.getAttribute("href")); });
  if ("IntersectionObserver" in window) {
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        if (!e.isIntersecting) return;
        links.forEach(function (a) {
          a.classList.toggle("active", a.getAttribute("href") === "#" + e.target.id);
        });
      });
    }, { rootMargin: "-40% 0px -55% 0px" });
    secs.forEach(function (s) { if (s) io.observe(s); });

    // Fade sections in as they enter the view
    var rv = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        if (e.isIntersecting) { e.target.classList.add("in"); rv.unobserve(e.target); }
      });
    }, { threshold: 0.08 });
    document.querySelectorAll("section.block").forEach(function (s) {
      s.classList.add("js-reveal");
      rv.observe(s);
    });
  }
})();
