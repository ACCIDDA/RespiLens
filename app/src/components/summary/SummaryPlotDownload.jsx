import { useRef } from "react";
import { ActionIcon, Group, Tooltip } from "@mantine/core";
import { IconDownload } from "@tabler/icons-react";
import {
  COMPACT_PLOT_EXPORT_SIZE,
  downloadChartPng,
} from "../../utils/downloadChartPng";

export const SummaryDownloadButton = ({ label, onClick }) => (
  <Tooltip label={`Download ${label} as PNG`}>
    <ActionIcon
      variant="subtle"
      color="gray"
      size="md"
      aria-label={`Download ${label} as PNG`}
      onClick={onClick}
    >
      <IconDownload size={18} />
    </ActionIcon>
  </Tooltip>
);

const SummaryPlotDownload = ({
  label,
  filename,
  compact = false,
  children,
}) => {
  const plotRef = useRef(null);

  return (
    <div>
      <Group justify="flex-end">
        <SummaryDownloadButton
          label={label}
          onClick={() =>
            downloadChartPng(plotRef.current, filename, {
              useRoute: false,
              includeLegend: true,
              ...(compact && COMPACT_PLOT_EXPORT_SIZE),
            })
          }
        />
      </Group>
      <div ref={plotRef}>{children}</div>
    </div>
  );
};

export default SummaryPlotDownload;
