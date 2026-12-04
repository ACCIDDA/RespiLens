import { useRef } from "react";
import { ActionIcon, Group, Tooltip } from "@mantine/core";
import { IconDownload } from "@tabler/icons-react";
import { downloadChartPng } from "../../utils/downloadChartPng";

const COMPACT_EXPORT_SIZE = { minWidth: 800, minHeight: 400 };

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
        <Tooltip label="Download chart as PNG">
          <ActionIcon
            variant="subtle"
            color="gray"
            size="md"
            aria-label={`Download ${label} as PNG`}
            onClick={() =>
              downloadChartPng(plotRef.current, filename, {
                useRoute: false,
                includeLegend: true,
                ...(compact && COMPACT_EXPORT_SIZE),
              })
            }
          >
            <IconDownload size={18} />
          </ActionIcon>
        </Tooltip>
      </Group>
      <div ref={plotRef}>{children}</div>
    </div>
  );
};

export default SummaryPlotDownload;
