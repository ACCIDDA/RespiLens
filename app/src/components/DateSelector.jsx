import { useEffect, useCallback, useRef, useState } from "react";
import { Group, Text, ActionIcon, Button, Box, Tooltip } from "@mantine/core";
import {
  IconChevronLeft,
  IconChevronRight,
  IconX,
  IconPlus,
} from "@tabler/icons-react";
import { useKeyboardShortcut } from "../hooks/useKeyboardShortcut";
import ShortcutHint from "./ShortcutHint";

// Same cap as the forecast-date drag/click interaction
const MAX_DATES = 20;

const DateSelector = ({
  availableDates,
  selectedDates,
  setSelectedDates,
  activeDate,
  setActiveDate,
  multi = true,
  loading = false,
  // Compact: inline in a subtitle line (smaller, no remove button for a
  // single date, quieter "compare" button)
  compact = false,
}) => {
  const [keyMovementAnchor, setKeyMovementAnchor] = useState(activeDate); // keyMovement responsible for date keydown movement
  const firstDateBoxRef = useRef(null);
  const initialFocusTimer = useRef(null);

  useEffect(() => {
    if (activeDate) {
      setKeyMovementAnchor(activeDate);
    }
  }, [activeDate]);
  const hasDate = !!activeDate;
  useEffect(() => {
    if (hasDate && firstDateBoxRef.current) {
      initialFocusTimer.current = setTimeout(
        () => firstDateBoxRef.current?.focus(),
        100,
      );
      return () => clearTimeout(initialFocusTimer.current);
    }
  }, [hasDate]);
  const handleMove = useCallback(
    (dateToMove, direction) => {
      if (!dateToMove) return;

      const sortedDates = [...selectedDates].sort();
      const dateIndex = availableDates.indexOf(dateToMove);
      const currentPositionInSelected = sortedDates.indexOf(dateToMove);
      const targetDate = availableDates[dateIndex + direction];

      if (!targetDate) return;

      const isBlocked =
        direction === -1
          ? currentPositionInSelected > 0 &&
            targetDate === sortedDates[currentPositionInSelected - 1]
          : currentPositionInSelected < sortedDates.length - 1 &&
            targetDate === sortedDates[currentPositionInSelected + 1];

      if (!isBlocked) {
        const newDates = selectedDates.map((d) =>
          d === dateToMove ? targetDate : d,
        );

        setSelectedDates(newDates.sort());

        setActiveDate(targetDate);

        setKeyMovementAnchor(targetDate);
      }
    },
    [availableDates, selectedDates, setSelectedDates, setActiveDate],
  );

  useEffect(() => {
    const handleKeyDown = (event) => {
      if (!keyMovementAnchor) return;
      if (["INPUT", "TEXTAREA"].includes(event.target.tagName)) return;

      if (event.key === "ArrowLeft") {
        event.preventDefault();
        handleMove(keyMovementAnchor, -1);
      } else if (event.key === "ArrowRight") {
        event.preventDefault();
        handleMove(keyMovementAnchor, 1);
      }
    };

    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [handleMove, keyMovementAnchor]);

  const sortedDates = [...selectedDates].sort();
  const latestIdx = availableDates.indexOf(sortedDates.at(-1));
  const earliestIdx = availableDates.indexOf(sortedDates[0]);
  const dateToAdd =
    latestIdx < availableDates.length - 1
      ? availableDates[latestIdx + 1]
      : availableDates[earliestIdx - 1];
  const showAddDate = multi && selectedDates.length < MAX_DATES;
  const canAddDate =
    showAddDate &&
    !loading &&
    Boolean(dateToAdd) &&
    !selectedDates.includes(dateToAdd);

  const handleAddDate = () => {
    if (!canAddDate) return;
    clearTimeout(initialFocusTimer.current);
    setSelectedDates([...selectedDates, dateToAdd].sort());
    setActiveDate(dateToAdd);
    setKeyMovementAnchor(dateToAdd);
  };
  useKeyboardShortcut(
    "a",
    (event) => {
      if (!event.repeat) handleAddDate();
    },
    canAddDate,
  );

  return (
    <Group
      gap={compact ? 6 : { base: "xs", sm: "md" }}
      justify={compact ? "flex-start" : "center"}
      wrap="wrap"
      // In compact mode the selector sits beside a label: let it shrink and
      // wrap onto extra lines instead of widening the page
      style={compact ? { flex: "1 1 0", minWidth: 0, rowGap: 2 } : undefined}
    >
      {selectedDates.map((date, index) => (
        <Group key={date} gap={compact ? 2 : "xs"} align="center" wrap="nowrap">
          <ActionIcon
            onClick={() => handleMove(date, -1)}
            disabled={
              availableDates.indexOf(date) === 0 ||
              selectedDates.includes(
                availableDates[availableDates.indexOf(date) - 1],
              )
            }
            variant="subtle"
            color={compact ? "gray" : undefined}
            className={compact ? "respilens-quiet-icon" : undefined}
            size={compact ? "sm" : { base: "sm", sm: "md" }}
          >
            <IconChevronLeft size={18} />
          </ActionIcon>

          <Box
            ref={index === 0 ? firstDateBoxRef : null}
            tabIndex={0}
            onFocus={() => {
              setKeyMovementAnchor(date);
              setActiveDate(date);
            }}
            onClick={() => {
              setKeyMovementAnchor(date);
              setActiveDate(date);
            }}
            style={{ outline: "none", cursor: "pointer" }}
          >
            <Group gap="xs" align="center" wrap="nowrap">
              <Text
                fw={500}
                c={date === activeDate ? "blue" : "dimmed"}
                size={compact ? "sm" : { base: "xs", sm: "sm" }}
                style={{
                  minWidth: "fit-content",
                  whiteSpace: "nowrap",
                  textDecoration:
                    date === keyMovementAnchor &&
                    (!compact || selectedDates.length > 1)
                      ? "underline"
                      : "none",
                  textUnderlineOffset: "4px",
                }}
              >
                {date}
              </Text>

              {multi && !(compact && selectedDates.length === 1) && (
                <ActionIcon
                  onClick={(e) => {
                    e.stopPropagation();
                    const newDates = selectedDates.filter((d) => d !== date);
                    setSelectedDates(newDates);
                    if (date === keyMovementAnchor && newDates.length > 0) {
                      const fallback = newDates[0];
                      setActiveDate(fallback);
                      setKeyMovementAnchor(fallback);
                    }
                  }}
                  disabled={selectedDates.length === 1}
                  variant="subtle"
                  size="xs"
                  color="red"
                >
                  <IconX size={10} />
                </ActionIcon>
              )}
            </Group>
          </Box>

          <ActionIcon
            onClick={() => handleMove(date, 1)}
            disabled={
              availableDates.indexOf(date) === availableDates.length - 1 ||
              selectedDates.includes(
                availableDates[availableDates.indexOf(date) + 1],
              )
            }
            variant="subtle"
            color={compact ? "gray" : undefined}
            className={compact ? "respilens-quiet-icon" : undefined}
            size={compact ? "sm" : { base: "sm", sm: "md" }}
          >
            <IconChevronRight size={18} />
          </ActionIcon>
        </Group>
      ))}

      {/* Add Date Button (icon-only in compact mode) */}
      {showAddDate && (
        <Tooltip
          label={<ShortcutHint label="Add a date to compare" shortcut="a" />}
          openDelay={300}
        >
          {compact ? (
            <ActionIcon
              variant="subtle"
              size="sm"
              onClick={handleAddDate}
              disabled={!canAddDate}
              aria-label="Add a date to compare"
              aria-keyshortcuts="A"
            >
              <IconPlus size={16} />
            </ActionIcon>
          ) : (
            <Button
              onClick={handleAddDate}
              disabled={!canAddDate}
              aria-keyshortcuts="A"
              variant="light"
              size="xs"
              leftSection={<IconPlus size={14} />}
            >
              Add Date
            </Button>
          )}
        </Tooltip>
      )}
    </Group>
  );
};

export default DateSelector;
