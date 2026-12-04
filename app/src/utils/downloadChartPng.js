import Plotly from "plotly.js/dist/plotly";
import {
  buildPlotDownloadName,
  PLOT_DOWNLOAD_IMAGE_SCALE,
} from "./plotDownloadName";

export const COMPACT_PLOT_EXPORT_SIZE = { minWidth: 800, minHeight: 400 };

const withMinimumFontSize = (font, minimum) => ({
  ...font,
  size: Math.max(font?.size ?? 0, minimum),
});

// Capture the first chart in the container at its current axis ranges.
export const prepareChartPng = (
  container,
  { minWidth = 0, minHeight = 0, includeLegend = false } = {},
) => {
  const plot = container?.querySelector?.(".js-plotly-plot") || container;
  if (!plot?._fullLayout) return;

  const full = plot._fullLayout;
  const width = Math.max(full.width, minWidth);
  const height = Math.max(full.height, minHeight);
  const enlarged = width > full.width || height > full.height;
  const layout = { ...plot.layout };
  if (enlarged) {
    layout.font = withMinimumFontSize(layout.font, 14);
    if (layout.legend) {
      layout.legend = {
        ...layout.legend,
        font: withMinimumFontSize(layout.legend.font, 12),
      };
    }
  }
  if (includeLegend && !full.showlegend) {
    layout.showlegend = true;
    layout.legend = {
      ...layout.legend,
      orientation: "h",
      x: 0,
      xanchor: "left",
      y: 1.02,
      yanchor: "bottom",
    };
  }

  Object.keys(full)
    .filter((key) => /^[xy]axis\d*$/.test(key))
    .forEach((key) => {
      const axis = layout[key];
      layout[key] = {
        ...axis,
        range: [...full[key].range],
        autorange: false,
        ...(enlarged && {
          tickfont: withMinimumFontSize(axis?.tickfont, 12),
          ...(axis?.title?.text && {
            title: {
              ...axis.title,
              font: withMinimumFontSize(axis.title.font, 14),
            },
          }),
        }),
        ...(key.startsWith("x") && {
          rangeslider: { visible: false },
          rangeselector: { visible: false },
        }),
      };
    });

  return {
    figure: { data: plot.data, layout },
    options: {
      width,
      height,
      format: "png",
      scale: PLOT_DOWNLOAD_IMAGE_SCALE,
      // Charts are transparent on the page; give the image a background
      setBackground: "opaque",
    },
  };
};

export const downloadChartPng = (
  container,
  fallbackName,
  { useRoute = true, ...options } = {},
) => {
  const image = prepareChartPng(container, options);
  if (!image) return;

  return Plotly.downloadImage(image.figure, {
    ...image.options,
    filename: buildPlotDownloadName(fallbackName, { useRoute }),
  });
};
