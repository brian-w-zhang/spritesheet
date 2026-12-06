// Adds the spreadsheet chrome to every <section class="slide">: formula bar (data-cell, data-f), column letters,
// row numbers and the sheet tabs (one per slide, the current one selected).
(function () {
  const slides = [...document.querySelectorAll(".slide")];
  const names = slides.map(s => s.dataset.tab);
  const L = "ABCDEFGHIJKLMNOPQRSTUVWX";
  slides.forEach((s, i) => {
    const body = s.querySelector(".body");
    const fb = document.createElement("div");
    fb.className = "fbar";
    fb.innerHTML = `<span class="nb"></span><span class="fx">fx</span><code></code>`;
    fb.querySelector(".nb").textContent = s.dataset.cell || "A1";
    fb.querySelector("code").textContent = s.dataset.f || "";
    const cols = document.createElement("div");
    cols.className = "cols";
    cols.innerHTML = "<span></span>" + [...L].map(c => `<span>${c}</span>`).join("");
    const rows = document.createElement("div");
    rows.className = "rows";
    rows.innerHTML = Array.from({ length: 24 }, (_, k) => `<span>${k + 1}</span>`).join("");
    body.prepend(rows);
    const tabs = document.createElement("div");
    tabs.className = "tabs";
    names.forEach((n, k) => {
      const t = document.createElement("span");
      t.textContent = n;
      if (k === i) t.className = "on";
      tabs.appendChild(t);
    });
    s.prepend(cols);
    s.prepend(fb);
    s.appendChild(tabs);
  });
})();
