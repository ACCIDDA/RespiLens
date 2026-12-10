import {
  buildPlotDownloadName,
  PLOT_DOWNLOAD_IMAGE_SCALE,
} from "../../utils/plotDownloadName";

const svgElement = (tag, attributes, text) => {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attributes)) {
    node.setAttribute(name, value);
  }
  if (text != null) node.textContent = text;
  return node;
};

export const renderSummaryMapPng = async (map, { title, subtitle, legend }) => {
  const { width, height } = map.viewBox.baseVal;
  const headerHeight = title ? 86 : 0;
  const exportHeight = headerHeight + height + 80;
  const padding = 24;
  const svg = svgElement("svg", {
    width,
    height: exportHeight,
    viewBox: `0 0 ${width} ${exportHeight}`,
    color: "#172033",
    fill: "currentColor",
    "font-family": "system-ui, sans-serif",
  });
  const mapCopy = map.cloneNode(true);
  mapCopy
    .querySelectorAll("[data-hide-in-export]")
    .forEach((node) => node.remove());
  mapCopy.removeAttribute("style");
  mapCopy.setAttribute("y", headerHeight);
  mapCopy.setAttribute("width", width);
  mapCopy.setAttribute("height", height);

  if (title)
    svg.append(
      svgElement(
        "text",
        { x: padding, y: 34, "font-size": 24, "font-weight": 700 },
        title,
      ),
      svgElement("text", { x: padding, y: 64, "font-size": 18 }, subtitle),
    );
  svg.append(mapCopy);

  const swatchWidth = (width - padding * 2) / legend.length;
  const legendTop = headerHeight + height + 12;
  legend.forEach(({ color, label }, index) => {
    const x = padding + index * swatchWidth;
    svg.append(
      svgElement("rect", {
        x,
        y: legendTop,
        width: swatchWidth - 12,
        height: 16,
        fill: color,
        stroke: "#adb5bd",
      }),
      svgElement("text", { x, y: legendTop + 39, "font-size": 17 }, label),
    );
  });

  const source = URL.createObjectURL(
    new Blob([new XMLSerializer().serializeToString(svg)], {
      type: "image/svg+xml;charset=utf-8",
    }),
  );
  try {
    const image = new Image();
    image.src = source;
    await image.decode();
    const canvas = document.createElement("canvas");
    canvas.width = width * PLOT_DOWNLOAD_IMAGE_SCALE;
    canvas.height = exportHeight * PLOT_DOWNLOAD_IMAGE_SCALE;
    const context = canvas.getContext("2d");
    context.fillStyle = "#fff";
    context.fillRect(0, 0, canvas.width, canvas.height);
    context.drawImage(image, 0, 0, canvas.width, canvas.height);

    const png = await new Promise((resolve) =>
      canvas.toBlob(resolve, "image/png"),
    );
    if (!png) throw new Error("Could not encode the map as PNG");

    return png;
  } finally {
    URL.revokeObjectURL(source);
  }
};

export const downloadSummaryMapPng = async (map, { filename, ...details }) => {
  const png = await renderSummaryMapPng(map, details);
  const url = URL.createObjectURL(png);
  const link = document.createElement("a");
  link.href = url;
  link.download = `${buildPlotDownloadName(filename, { useRoute: false })}.png`;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
};
