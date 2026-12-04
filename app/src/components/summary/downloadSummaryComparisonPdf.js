import Plotly from "plotly.js/dist/plotly";
import { PLOT_DOWNLOAD_IMAGE_SCALE } from "../../utils/plotDownloadName";
import { renderSummaryMapPng } from "./downloadSummaryMapPng";
import { saveSummaryPdf } from "./saveSummaryPdf";

const MARGIN = 32;
const ROW_HEIGHT = 15;
const TABLE_GAP = 22;

export const downloadSummaryComparisonPdf = async ({
  title,
  national,
  date,
  axisTitle,
  filename,
  periods,
  mapLegend,
  chart,
  chartLabels,
  colorScheme,
  referenceName,
  focusName,
  selectedName,
}) => {
  const { PDFDocument, PageSizes, StandardFonts, rgb } =
    await import("pdf-lib");
  const pdf = await PDFDocument.create();
  pdf.setTitle(`${title} - ${date}`);
  const bold = await pdf.embedFont(StandardFonts.HelveticaBold);
  const regular = await pdf.embedFont(StandardFonts.Helvetica);
  const ink = rgb(0.09, 0.13, 0.2);
  const muted = rgb(0.31, 0.36, 0.43);
  const rule = rgb(0.86, 0.89, 0.93);
  const [pageHeight, pageWidth] = national ? PageSizes.A3 : PageSizes.A4;
  const contentWidth = pageWidth - 2 * MARGIN;
  const headingY = pageHeight - 111;
  const mapWidth = national ? 515 : 440;
  const tableColumns = national ? 2 : 1;
  const rowsPerColumn = national ? 29 : 23;
  const rowsPerPage = tableColumns * rowsPerColumn;
  const tableWidth =
    (contentWidth - mapWidth - tableColumns * TABLE_GAP) / tableColumns;

  const addPage = (heading) => {
    const page = pdf.addPage([pageWidth, pageHeight]);
    page.drawText(title, {
      x: MARGIN,
      y: pageHeight - 47,
      font: bold,
      size: 24,
      color: ink,
    });
    page.drawText(`Forecast date: ${date}  |  ${axisTitle}`, {
      x: MARGIN,
      y: pageHeight - 69,
      font: regular,
      size: 12,
      color: muted,
    });
    page.drawLine({
      start: { x: MARGIN, y: pageHeight - 84 },
      end: { x: pageWidth - MARGIN, y: pageHeight - 84 },
      color: rule,
    });
    page.drawText(heading, {
      x: MARGIN,
      y: headingY,
      font: bold,
      size: 16,
      color: ink,
    });
    return page;
  };

  const drawRightAligned = (page, text, right, y, font = regular) => {
    const size = 10;
    page.drawText(text, {
      x: right - font.widthOfTextAtSize(text, size),
      y,
      font,
      size,
      color: ink,
    });
  };

  for (const period of periods) {
    const mapImage = period.map
      ? await pdf.embedPng(
          await (
            await renderSummaryMapPng(period.map, { legend: mapLegend })
          ).arrayBuffer(),
        )
      : null;

    for (let start = 0; start < period.rows.length; start += rowsPerPage) {
      const continued = start > 0 ? " (continued)" : "";
      const page = addPage(
        `${period.label}${continued}  |  Week ending ${period.week}`,
      );
      page.drawText(period.descriptions.join("\n"), {
        x: MARGIN,
        y: headingY - 24,
        font: regular,
        size: 11,
        lineHeight: 15,
        maxWidth: mapWidth,
        color: ink,
      });

      const mapTop = headingY - (national ? 124 : 94);
      if (mapImage) {
        const dimensions = mapImage.scaleToFit(mapWidth, mapTop - 64);
        const mapBottom = mapTop - dimensions.height;
        page.drawImage(mapImage, {
          ...dimensions,
          x: MARGIN + (mapWidth - dimensions.width) / 2,
          y: mapBottom,
        });
        page.drawText(
          "Color scale starts at the value shown for each swatch.",
          {
            x: MARGIN,
            y: mapBottom - 15,
            font: regular,
            size: 10,
            color: muted,
          },
        );
      } else {
        page.drawText("Map unavailable for this comparison.", {
          x: MARGIN,
          y: mapTop,
          font: regular,
          size: 11,
          color: muted,
        });
      }

      for (let column = 0; column < tableColumns; column += 1) {
        const offset = start + column * rowsPerColumn;
        const columnRows = period.rows.slice(offset, offset + rowsPerColumn);
        if (!columnRows.length) break;
        const tableX =
          MARGIN + mapWidth + TABLE_GAP + column * (tableWidth + TABLE_GAP);
        const tableRight = tableX + tableWidth;
        const valueRight = tableRight - (period.forecast ? 98 : 0);
        const tableY = headingY - 33;
        const nameWidth = valueRight - tableX - 62;
        page.drawText(national ? "State or territory" : "District", {
          x: tableX,
          y: tableY,
          font: bold,
          size: 10,
          color: ink,
        });
        drawRightAligned(page, "Value", valueRight, tableY, bold);
        if (period.forecast)
          drawRightAligned(page, "vs. reported", tableRight, tableY, bold);
        page.drawLine({
          start: { x: tableX, y: tableY - 5 },
          end: { x: tableRight, y: tableY - 5 },
          color: rule,
        });
        columnRows.forEach(({ name, value, change }, i) => {
          const y = tableY - 20 - i * ROW_HEIGHT;
          const nameSize = Math.min(
            10,
            (10 * nameWidth) / regular.widthOfTextAtSize(name, 10),
          );
          page.drawText(name, {
            x: tableX,
            y,
            font: regular,
            size: nameSize,
            color: ink,
          });
          drawRightAligned(page, value, valueRight, y);
          if (period.forecast) drawRightAligned(page, change, tableRight, y);
        });
      }
    }
  }

  const scatterPage = addPage("Reported values and 4-week forecasts");
  scatterPage.drawText(
    [
      `Circles show reported values. Diamonds show the ensemble median four weeks later. Lines connect the two values for each ${national ? "state or territory" : "district"}.`,
      referenceName &&
        `Purple marks the ${national ? "national" : "statewide"} reference (${referenceName}).`,
      focusName && `Red marks ${focusName}, the state shown in this summary.`,
      selectedName && `Orange marks the selected comparison (${selectedName}).`,
    ]
      .filter(Boolean)
      .join(" "),
    {
      x: MARGIN,
      y: headingY - 24,
      font: regular,
      size: 11,
      lineHeight: 15,
      maxWidth: contentWidth,
      color: ink,
    },
  );
  const layout = {
    ...chart.layout,
    font: { ...chart.layout.font, size: 14 },
    legend: {
      ...chart.layout.legend,
      font: { ...chart.layout.legend.font, size: 12 },
    },
    paper_bgcolor: colorScheme === "dark" ? "#1a1b1e" : "#fff",
    xaxis: {
      ...chart.layout.xaxis,
      tickfont: { ...chart.layout.xaxis.tickfont, size: 12 },
      title: { ...chart.layout.xaxis.title, font: { size: 14 } },
      autorange: true,
    },
    // Include all ranked locations even when the page shows a compact preview.
    yaxis: {
      ...chart.layout.yaxis,
      tickfont: { ...chart.layout.yaxis.tickfont, size: 12 },
      categoryorder: "array",
      categoryarray: chartLabels,
      autorange: false,
      range: [-0.5, chartLabels.length - 0.5],
    },
  };
  const chartPng = await pdf.embedPng(
    await Plotly.toImage(
      { data: chart.data, layout },
      {
        format: "png",
        width: national ? 1120 : 850,
        height: Math.max(national ? 620 : 460, chartLabels.length * 15 + 76),
        scale: PLOT_DOWNLOAD_IMAGE_SCALE,
      },
    ),
  );
  const chartTop = headingY - 66;
  const chartSize = chartPng.scaleToFit(contentWidth, chartTop - 48);
  scatterPage.drawImage(chartPng, {
    ...chartSize,
    x: MARGIN + (contentWidth - chartSize.width) / 2,
    y: chartTop - chartSize.height,
  });

  const pages = pdf.getPages();
  pages.forEach((page, index) => {
    drawRightAligned(
      page,
      `${index + 1} / ${pages.length}`,
      pageWidth - MARGIN,
      MARGIN,
    );
  });
  await saveSummaryPdf(pdf, filename);
};
