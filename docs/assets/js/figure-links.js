// Anchor coordinates live in each figure's viewBox. Draw the rest in CSS pixels
// to keep the stroke and arrowhead consistent when the page reflows.
(() => {
  // Start on the line of a wrapped phrase facing the figure. Bow gently
  // across the intervening prose, with a shallower arc for small gaps.
  function curve(lines, figure, tip) {
    const first = lines[0];
    const last = lines[lines.length - 1];
    const above = figure.bottom <= first.top;
    const beside = !above && figure.top < last.bottom;
    const line = above ? first : last;
    const mid = (line.left + line.right) / 2;
    const offset = Math.min(line.width / 4, Math.abs(tip.x - mid) / 2);
    const x = beside ? line.right : mid + Math.sign(tip.x - mid) * offset;
    const y = beside ? (line.top + line.bottom) / 2 : above ? line.top : line.bottom;
    const dx = tip.x - x;
    const dy = tip.y - y;
    const bend = Math.min(0.28, 54 / Math.hypot(dx, dy));
    const cx = x + dx / 2 + dy * bend;
    // Limit the vertical bend near the text so the curve leaves the label cleanly.
    const lift = beside ? dx * bend : Math.sign(dx) * Math.min(Math.abs(dx) * bend, Math.abs(dy) * 0.36);
    const cy = y + dy / 2 - lift;
    return `M${x} ${y} Q${cx} ${cy} ${tip.x} ${tip.y}`;
  }

  document.querySelectorAll('.figure-overlay[data-anchor]').forEach(overlay => {
    const svg = overlay.querySelector('svg');
    const group = overlay.closest('.figure-example');
    const control = overlay.control;
    const labels = Array.from(control.labels);
    let source = labels.find(label => label !== overlay);
    const anchor = new DOMPoint(...overlay.dataset.anchor.split(' ').map(Number));
    const id = overlay.htmlFor;
    const link = document.createElementNS(svg.namespaceURI, 'svg');
    link.classList.add('figure-connector');
    // A faint, wider copy adds crayon grain at the edges of the unfiltered line.
    link.innerHTML = `
      <defs>
        <marker id="tip-${id}" orient="auto" markerUnits="userSpaceOnUse"
                markerWidth="17" markerHeight="16" refX="14" refY="8">
          <path d="M3 2.5 Q8 7 14 8 Q7 9.5 4 14" />
        </marker>
        <filter id="crayon-${id}" filterUnits="userSpaceOnUse">
          <feTurbulence type="fractalNoise" baseFrequency=".31" numOctaves="3" seed="7" result="grain" />
          <feDisplacementMap in="SourceGraphic" in2="grain" scale="3.7"
                             xChannelSelector="R" yChannelSelector="G" result="wax" />
          <feComposite in="wax" in2="grain" operator="in" />
        </filter>
      </defs>
      <path id="line-${id}" marker-end="url(#tip-${id})" />
      <use href="#line-${id}" filter="url(#crayon-${id})" />`;
    const path = link.querySelector(':scope > path');
    const filter = link.querySelector('filter');
    overlay.append(link);

    function draw() {
      const matrix = svg.getScreenCTM();
      const lines = source.getClientRects();
      if (!matrix || !matrix.a || !lines.length) return;
      const figure = svg.getBoundingClientRect();
      const column = group.getBoundingClientRect();
      // Include the paragraph and both gutters, even if the figure floats.
      const x = column.left - 14;
      const y = Math.min(column.top, figure.top);
      const width = column.width + 28;
      const height = Math.max(column.bottom, figure.bottom) - y;
      link.style.cssText = `left:${x - figure.left}px;top:${y - figure.top}px;width:${width}px;height:${height}px`;
      link.setAttribute('viewBox', `${x} ${y} ${width} ${height}`);
      const tip = anchor.matrixTransform(matrix);
      path.setAttribute('d', curve(lines, figure, tip));

      // The path's bounding box excludes the arrowhead. Allow room for it
      // even on short connectors, and only texture this part of the SVG.
      const box = path.getBBox();
      const pad = 16;
      filter.setAttribute('x', box.x - pad);
      filter.setAttribute('y', box.y - pad);
      filter.setAttribute('width', box.width + 2 * pad);
      filter.setAttribute('height', box.height + 2 * pad);
    }

    labels.forEach(label => {
      // Toggle without moving focus or scrolling. Tab still focuses the checkbox.
      label.addEventListener('click', event => {
        event.preventDefault();
        control.click();
      });

      // Both mentions of the encoder point to the same highlighted rectangle.
      if (label === overlay) return;
      label.addEventListener('pointerenter', () => {
        if (source === label) return;
        source = label;
        draw();
      });
    });
    const resize = new ResizeObserver(draw);
    resize.observe(group);
    resize.observe(svg);
    document.fonts.ready.then(draw);
  });
})();
