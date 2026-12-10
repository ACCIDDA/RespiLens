import { buildPlotDownloadName } from "../../utils/plotDownloadName";

export const saveSummaryPdf = async (pdf, filename) => {
  const bytes = await pdf.save();
  const url = URL.createObjectURL(
    new Blob([bytes], { type: "application/pdf" }),
  );
  const link = document.createElement("a");
  link.href = url;
  link.download = `${buildPlotDownloadName(filename, { useRoute: false })}.pdf`;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
};
