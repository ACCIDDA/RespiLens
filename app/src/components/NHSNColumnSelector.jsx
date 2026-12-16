import { Stack, Group, Text, SimpleGrid, Select } from "@mantine/core";
import { getPathogenColor } from "../theme/pathogenColors";
import SeriesToggleChips from "./controls/SeriesToggleChips";

const SUBCATEGORIES = [
  { key: "total", label: "Total" },
  { key: "icu", label: "ICU patients" },
  { key: "byAge", label: "By Age" },
  { key: "adult", label: "Adult" },
  { key: "pediatric", label: "Pediatric" },
  { key: "inpatientBeds", label: "Inpatient beds" },
  { key: "icuBeds", label: "ICU beds" },
];

const DISEASE_SECTIONS = [
  { key: "covid", name: "COVID-19", pathogen: "covid" },
  { key: "influenza", name: "Influenza", pathogen: "flu" },
  { key: "rsv", name: "RSV", pathogen: "rsv" },
];

const AGE_RANGES = ["0-4", "5-17", "18-49", "50-64", "65-74", "75+"];

const emptyGroups = (categories) =>
  Object.fromEntries(categories.map(({ key }) => [key, []]));

const pathogenGroups = (categories) =>
  Object.fromEntries(
    DISEASE_SECTIONS.map(({ key }) => [key, emptyGroups(categories)]),
  );

const organizeByDisease = (columns) => {
  const diseases = pathogenGroups(SUBCATEGORIES);
  const beds = { inpatientBeds: [], icuBeds: [] };
  const other = [];

  const sortByAge = (a, b) => {
    const aAge = AGE_RANGES.findIndex((age) => a.includes(age));
    const bAge = AGE_RANGES.findIndex((age) => b.includes(age));
    if (aAge !== -1 && bAge !== -1) return aAge - bAge;
    return a.localeCompare(b);
  };

  columns.forEach((col) => {
    const colLower = col
      .toLowerCase()
      .replace(/^(number|percent) hospitals reporting\s+/, "");

    const disease = DISEASE_SECTIONS.find(({ key }) => colLower.includes(key));
    if (colLower.includes("bed")) {
      const group = disease ? diseases[disease.key] : beds;
      group[colLower.includes("icu") ? "icuBeds" : "inpatientBeds"].push(col);
      return;
    }

    if (!disease) {
      other.push(col);
      return;
    }
    const group = diseases[disease.key];
    if (colLower.includes("icu")) group.icu.push(col);
    else if (
      colLower.includes("unknown age") ||
      AGE_RANGES.some((age) => colLower.includes(age))
    )
      group.byAge.push(col);
    else if (/pedi?atric/.test(colLower)) group.pediatric.push(col);
    else if (colLower.includes("adult")) group.adult.push(col);
    else group.total.push(col);
  });

  // Sort within each subcategory
  Object.values(diseases).forEach((disease) => {
    Object.keys(disease).forEach((key) => {
      disease[key].sort(sortByAge);
    });
  });

  Object.values(beds).forEach((columns) => columns.sort());

  return { diseases, beds, other: other.sort() };
};

const NHSNColumnSelector = ({
  availableColumns,
  selectedColumns,
  setSelectedColumns,
  seriesColors,
  seriesSymbols,
  nameMap,
  selectedTarget,
  availableTargets,
  onTargetChange,
  loading,
}) => {
  const { diseases, beds, other } = organizeByDisease(availableColumns);

  const renderChips = (columns) => (
    <SeriesToggleChips
      columns={columns}
      selectedColumns={selectedColumns}
      setSelectedColumns={setSelectedColumns}
      colors={seriesColors}
      symbols={seriesSymbols}
      labels={nameMap}
    />
  );

  const renderRow = (label, columns) =>
    columns.length > 0 && (
      <div
        key={label}
        className="respilens-nhsn-category"
        role="group"
        aria-label={label}
      >
        <Text
          size="xs"
          fw={600}
          c="dimmed"
          className="respilens-nhsn-category-label"
        >
          {label}:
        </Text>
        <Group gap="xs">{renderChips(columns)}</Group>
      </div>
    );

  const sections = DISEASE_SECTIONS.filter(({ key }) =>
    Object.values(diseases[key]).some((columns) => columns.length),
  );

  return (
    <Stack gap="lg">
      <Group justify="space-between" align="center">
        <Group gap="sm" align="center">
          <Select
            label="Column unit"
            placeholder="Choose a column unit"
            data={availableTargets || []}
            value={selectedTarget}
            onChange={onTargetChange}
            disabled={loading}
            allowDeselect={false}
            style={{ width: 300 }}
            aria-label="Select column unit for NHSN data"
          />
        </Group>
      </Group>

      {sections.length > 0 && (
        <SimpleGrid cols={{ base: 1, sm: 2, md: 3 }} spacing="lg">
          {sections.map(({ key: diseaseKey, name, pathogen }) => (
            <Stack key={diseaseKey} gap="xs">
              <Group gap={8} wrap="nowrap">
                <span
                  aria-hidden="true"
                  style={{
                    width: 10,
                    height: 10,
                    borderRadius: 3,
                    background: getPathogenColor(pathogen),
                  }}
                />
                <Text size="sm" fw={700}>
                  {name}
                </Text>
              </Group>
              {SUBCATEGORIES.map(({ key, label }) =>
                renderRow(label, diseases[diseaseKey][key]),
              )}
            </Stack>
          ))}
        </SimpleGrid>
      )}
      {beds.inpatientBeds.length + beds.icuBeds.length + other.length > 0 && (
        <Stack gap="xs">
          <Text component="h3" size="sm" fw={600}>
            All Diseases
          </Text>
          {renderRow("Inpatient beds", beds.inpatientBeds)}
          {renderRow("ICU beds", beds.icuBeds)}
          {renderRow("Other", other)}
        </Stack>
      )}
    </Stack>
  );
};

export default NHSNColumnSelector;
