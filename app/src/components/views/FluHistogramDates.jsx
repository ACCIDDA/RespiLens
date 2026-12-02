import { useLayoutEffect, useRef, useState } from "react";
import { ActionIcon, Group, Stack, Text } from "@mantine/core";
import { IconChevronLeft, IconChevronRight } from "@tabler/icons-react";

const FluHistogramDates = ({
  referenceDate,
  targetEndDate,
  earlierDate,
  laterDate,
  selectTargetEndDate,
}) => {
  const ref = useRef(null);
  const [position, setPosition] = useState(null);

  useLayoutEffect(() => {
    const overlay = ref.current;
    const container = overlay.parentElement;
    let plot;
    let frame;

    const measure = () => {
      const title = plot.querySelector(".x2title");
      if (!title) {
        setPosition(null);
        return;
      }
      const bounds = container.getBoundingClientRect();
      const anchor = title.getBoundingClientRect();
      const halfWidth = overlay.offsetWidth / 2;
      const center = anchor.left + anchor.width / 2 - bounds.left;
      const left = Math.round(
        Math.max(halfWidth, Math.min(center, bounds.width - halfWidth)),
      );
      const top = Math.round(anchor.top - bounds.top);
      setPosition((previous) =>
        previous?.left === left && previous.top === top
          ? previous
          : { left, top },
      );
    };

    const observer = new ResizeObserver(measure);
    const attach = () => {
      plot = container.querySelector(".js-plotly-plot");
      if (typeof plot?.on !== "function") {
        frame = requestAnimationFrame(attach);
        return;
      }
      plot.on("plotly_afterplot", measure);
      observer.observe(plot);
      observer.observe(overlay);
      measure();
    };
    attach();
    return () => {
      cancelAnimationFrame(frame);
      observer.disconnect();
      plot?.removeListener?.("plotly_afterplot", measure);
    };
  }, []);

  return (
    <Stack
      ref={ref}
      className={position ? "respilens-flu-histogram-dates" : undefined}
      align="center"
      gap={0}
      style={{
        position: "absolute",
        ...position,
        visibility: position ? "visible" : "hidden",
        transform: "translateX(-50%)",
        whiteSpace: "nowrap",
      }}
    >
      <Text size="xs" c="dimmed" lh="16px">
        reference date: {referenceDate}
      </Text>
      <Group
        role="group"
        aria-label="Histogram target end date"
        gap={2}
        wrap="nowrap"
      >
        <ActionIcon
          variant="subtle"
          color="gray"
          size={22}
          aria-label="Earlier target end date"
          title="Earlier target end date"
          disabled={!earlierDate}
          onClick={() => selectTargetEndDate(earlierDate)}
        >
          <IconChevronLeft size={14} />
        </ActionIcon>
        <Text size="xs" c="dimmed" aria-live="polite">
          target end date: {targetEndDate}
        </Text>
        <ActionIcon
          variant="subtle"
          color="gray"
          size={22}
          aria-label="Later target end date"
          title="Later target end date"
          disabled={!laterDate}
          onClick={() => selectTargetEndDate(laterDate)}
        >
          <IconChevronRight size={14} />
        </ActionIcon>
      </Group>
    </Stack>
  );
};

export default FluHistogramDates;
