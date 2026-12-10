import Plotly from "plotly.js/dist/plotly";
import { prepareChartPng } from "../../utils/downloadChartPng";
import { targetDisplayNameMap } from "../../utils/mapUtils";
import { saveSummaryPdf } from "./saveSummaryPdf";

const MARGIN = 36;
const GAP = 18;
const COLUMNS = 3;
const ROWS = 2;
const PLOTS_PER_PAGE = COLUMNS * ROWS;

export const downloadDistrictForecastsPdf = async (
  tiles,
  districts,
  { stateName, date, filename, colorScheme },
) => {
  const plots = districts.map(({ title, target }, index) => ({
    title,
    target,
    image: prepareChartPng(tiles[index], {
      minWidth: 540,
      minHeight: 390,
      includeLegend: true,
    }),
  }));
  if (!plots.length || plots.some(({ image }) => !image)) {
    throw new Error("District plots are still loading");
  }

  const { PDFDocument, PageSizes, StandardFonts, rgb } =
    await import("pdf-lib");
  const pdf = await PDFDocument.create();
  pdf.setTitle(`${stateName} MetroCast district forecasts - ${date}`);
  const bold = await pdf.embedFont(StandardFonts.HelveticaBold);
  const regular = await pdf.embedFont(StandardFonts.Helvetica);
  const ink = rgb(0.09, 0.13, 0.2);
  const muted = rgb(0.31, 0.36, 0.43);
  const [pageHeight, pageWidth] = PageSizes.A3;
  const gridTop = pageHeight - 105;
  const tileWidth = (pageWidth - 2 * MARGIN - (COLUMNS - 1) * GAP) / COLUMNS;
  const tileHeight = (gridTop - MARGIN - 24 - (ROWS - 1) * GAP) / ROWS;
  const pageCount = Math.ceil(plots.length / PLOTS_PER_PAGE);

  for (let pageIndex = 0; pageIndex < pageCount; pageIndex += 1) {
    const page = pdf.addPage([pageWidth, pageHeight]);
    page.drawText(`${stateName} MetroCast district forecasts`, {
      x: MARGIN,
      y: pageHeight - 54,
      font: bold,
      size: 26,
      color: ink,
    });
    page.drawText(`Forecast date: ${date}`, {
      x: MARGIN,
      y: pageHeight - 78,
      font: regular,
      size: 14,
      color: muted,
    });
    const pageNumber = `${pageIndex + 1} / ${pageCount}`;
    page.drawText(pageNumber, {
      x: pageWidth - MARGIN - regular.widthOfTextAtSize(pageNumber, 12),
      y: MARGIN,
      font: regular,
      size: 12,
      color: muted,
    });

    const start = pageIndex * PLOTS_PER_PAGE;
    for (const [index, { image, title, target }] of plots
      .slice(start, start + PLOTS_PER_PAGE)
      .entries()) {
      const x = MARGIN + (index % COLUMNS) * (tileWidth + GAP);
      const top = gridTop - Math.floor(index / COLUMNS) * (tileHeight + GAP);
      const titleSize = Math.min(
        18,
        (18 * tileWidth) / bold.widthOfTextAtSize(title, 18),
      );
      page.drawText(title, {
        x,
        y: top - 18,
        font: bold,
        size: titleSize,
        color: ink,
      });
      page.drawText(targetDisplayNameMap[target] ?? target, {
        x,
        y: top - 37,
        font: regular,
        size: 11,
        color: muted,
      });

      if (colorScheme === "dark") image.figure.layout.paper_bgcolor = "#1a1b1e";
      const chart = await pdf.embedPng(
        await Plotly.toImage(image.figure, image.options),
      );
      const chartTop = top - 46;
      const dimensions = chart.scaleToFit(tileWidth, tileHeight - 46);
      page.drawImage(chart, {
        ...dimensions,
        x: x + (tileWidth - dimensions.width) / 2,
        y: chartTop - dimensions.height,
      });
    }
  }

  await saveSummaryPdf(pdf, filename);
};
