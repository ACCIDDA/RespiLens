import { Anchor, Group, List, Title } from "@mantine/core";
import { IconBrandGithub } from "@tabler/icons-react";
import { CFA, INSIGHT_NET } from "./branding";

// What each data source is, for the "About" window behind a chart's "From
// ..." caption: the forecast views (by view type) and the state summary
export const ABOUT_HUBS = {
  covid_forecasts: {
    title: (
      <Group gap="sm">
        <Title order={4}>COVID-19 Forecast Hub</Title>
        <Anchor
          href="https://github.com/CDCgov/covid19-forecast-hub"
          target="_blank"
          rel="noopener noreferrer"
          c="dimmed"
        >
          <IconBrandGithub size={20} />
        </Anchor>
      </Group>
    ),
    buttonLabel: "About COVID-19 Forecast Hub",
    content: (
      <>
        <div>
          Data for the RespiLens COVID-19 Forecasts view is retrieved from the
          COVID-19 Forecast Hub, which is an open challenge organized by the{" "}
          <a
            href="https://www.cdc.gov/cfa-modeling-and-forecasting/covid19-data-vis/index.html"
            target="_blank"
            rel="noopener noreferrer"
          >
            US CDC
          </a>{" "}
          designed to collect forecasts for the following two targets:
          <List spacing="xs" size="sm">
            <List.Item>Weekly new hospitalizations due to COVID-19</List.Item>
            <List.Item>
              Weekly incident percentage of emergency department visits due to
              COVID-19
            </List.Item>
          </List>
          RespiLens displays forecasts for all models, dates and targets. For
          attribution and more information, please visit the COVID-19 Forecast
          Hub{" "}
          <a
            href="https://github.com/CDCgov/covid19-forecast-hub"
            target="_blank"
            rel="noopener noreferrer"
          >
            GitHub repository
          </a>
          .
        </div>
        <div>
          <Title order={4} mb="xs">
            Forecasts
          </Title>
          <p>
            Forecasting teams submit probabilistic forecasts of these targets
            every Wednesday. RespiLens displays the 50%, 80%, and 95% prediction
            intervals for each model's forecast for a chosen date, shown on the
            plot with a shadow.
          </p>
        </div>
      </>
    ),
  },
  rsv_forecasts: {
    title: (
      <Group gap="sm">
        <Title order={4}>RSV Forecast Hub</Title>
        <Anchor
          href="https://github.com/CDCgov/rsv-forecast-hub"
          target="_blank"
          rel="noopener noreferrer"
          c="dimmed"
        >
          <IconBrandGithub size={20} />
        </Anchor>
      </Group>
    ),
    buttonLabel: "About RSV Forecast Hub",
    content: (
      <>
        <div>
          Data for the RespiLens RSV Forecasts view is retrieved from the RSV
          Forecast Hub, which is an open challenge organized by the US CDC
          designed to collect forecasts for the following two targets:
          <List spacing="xs" size="sm">
            <List.Item>Weekly new hospitalizations due to RSV</List.Item>
            <List.Item>
              Weekly incident percentage of emergency department visits due to
              RSV
            </List.Item>
          </List>
          RespiLens displays forecasts for all models, dates and targets. For
          attribution and more information, please visit the RSV Forecast Hub{" "}
          <a
            href="https://github.com/CDCgov/rsv-forecast-hub"
            target="_blank"
            rel="noopener noreferrer"
          >
            GitHub repository
          </a>
          .
        </div>
        <div>
          <Title order={4} mb="xs">
            Forecasts
          </Title>
          <p>
            Forecasting teams submit probabilistic forecasts of these targets
            every Wednesday of the RSV season. RespiLens displays the 50%, 80%,
            and 95% prediction intervals for each model's forecast for a chosen
            date, shown as shaded bands.
          </p>
        </div>
      </>
    ),
  },
  flu_peak: {
    title: (
      <Group gap="sm">
        <Title order={4}>FluSight Forecast Hub</Title>
        <Anchor
          href="https://github.com/cdcepi/FluSight-forecast-hub"
          target="_blank"
          rel="noopener noreferrer"
          c="dimmed"
        >
          <IconBrandGithub size={20} />
        </Anchor>
      </Group>
    ),
    buttonLabel: "About FluSight",
    content: (
      <>
        <p>
          Data for the RespiLens Flu Peaks view is retrieved from FluSight,
          which is an open challenge organized by the US CDC designed to collect{" "}
          <a
            href="https://www.cdc.gov/flu-forecasting/about/index.html"
            target="_blank"
            rel="noopener noreferrer"
          >
            influenza forecasts
          </a>{" "}
          during the flu season. RespiLens displays forecasts for all models,
          dates and targets. For attribution and more information, please visit
          the FluSight{" "}
          <a
            href="https://github.com/cdcepi/FluSight-forecast-hub"
            target="_blank"
            rel="noopener noreferrer"
          >
            GitHub repository
          </a>
          .
        </p>
        <div>
          <Title order={4} mb="xs">
            Forecasts
          </Title>
          <p>
            Forecasting teams submit probabilistic forecasts of these targets
            every Wednesday of the flu season. RespiLens displays the 50%, 80%,
            and 95% prediction intervals for each model's forecast for a chosen
            date, shown as shaded bands.
          </p>
          <Title order={4} mb="xs">
            Peaks
          </Title>
          <p>
            Some teams elect to submit predictions for peak influenza burden
            (for which week the peak is expected, and what the hospitalization
            burden is projected to be). This data is displayed in our Flu Peaks
            view, where you can view participating models' median forecast for
            peak flu burden during the current season.
          </p>
        </div>
      </>
    ),
  },
  flu_forecasts: {
    title: (
      <Group gap="sm">
        <Title order={4}>FluSight Forecast Hub</Title>
        <Anchor
          href="https://github.com/cdcepi/FluSight-forecast-hub"
          target="_blank"
          rel="noopener noreferrer"
          c="dimmed"
        >
          <IconBrandGithub size={20} />
        </Anchor>
      </Group>
    ),
    buttonLabel: "About FluSight",
    content: (
      <>
        <p>
          Data for the RespiLens Flu Projections view is retrieved from
          FluSight, which is an open challenge organized by the US CDC designed
          to collect{" "}
          <a
            href="https://www.cdc.gov/flu-forecasting/about/index.html"
            target="_blank"
            rel="noopener noreferrer"
          >
            influenza forecasts
          </a>{" "}
          during the flu season. RespiLens displays forecasts for all models,
          dates and targets. For attribution and more information, please visit
          the FluSight{" "}
          <a
            href="https://github.com/cdcepi/FluSight-forecast-hub"
            target="_blank"
            rel="noopener noreferrer"
          >
            GitHub repository
          </a>
          .
        </p>
        <div>
          <Title order={4} mb="xs">
            Forecasts
          </Title>
          <p>
            Forecasting teams submit probabilistic forecasts of these targets
            every Wednesday of the flu season. RespiLens displays the 50%, 80%,
            and 95% prediction intervals for each model's forecast for a chosen
            date, shown as shaded bands.
          </p>
          <Title order={4} mb="xs">
            Peaks
          </Title>
          <p>
            Some teams elect to submit predictions for peak influenza burden
            (for which week the peak is expected, and what the hospitalization
            burden is projected to be). This data is displayed in our Flu Peaks
            view, where you can view participating models' median forecast for
            peak flu burden during the current season.
          </p>
        </div>
      </>
    ),
  },
  fludetailed: {
    title: (
      <Group gap="sm">
        <Title order={4}>FluSight Forecast Hub</Title>
        <Anchor
          href="https://github.com/cdcepi/FluSight-forecast-hub"
          target="_blank"
          rel="noopener noreferrer"
          c="dimmed"
        >
          <IconBrandGithub size={20} />
        </Anchor>
      </Group>
    ),
    buttonLabel: "About FluSight",
    content: (
      <>
        <p>
          Data for the RespiLens Flu Detailed View is retrieved from FluSight,
          which is an open challenge organized by the US CDC designed to collect{" "}
          <a
            href="https://www.cdc.gov/flu-forecasting/about/index.html"
            target="_blank"
            rel="noopener noreferrer"
          >
            influenza forecasts
          </a>{" "}
          during the flu season. RespiLens displays forecasts for all models,
          dates and targets. For attribution and more information, please visit
          the FluSight{" "}
          <a
            href="https://github.com/cdcepi/FluSight-forecast-hub"
            target="_blank"
            rel="noopener noreferrer"
          >
            GitHub repository
          </a>
          .
        </p>
        <div>
          <Title order={4} mb="xs">
            Forecasts
          </Title>
          <p>
            Forecasting teams submit probabilistic forecasts of these targets
            every Wednesday of the flu season. RespiLens displays the 50%, 80%,
            and 95% prediction intervals for each model's forecast for a chosen
            date, shown as shaded bands.
          </p>
          <Title order={4} mb="xs">
            Peaks
          </Title>
          <p>
            Some teams elect to submit predictions for peak influenza burden
            (for which week the peak is expected, and what the hospitalization
            burden is projected to be). This data is displayed in our Flu Peaks
            view, where you can view participating models' median forecast for
            peak flu burden during the current season.
          </p>
        </div>
      </>
    ),
  },
  metrocast_forecasts: {
    title: (
      <Group gap="sm">
        <Title order={4}>Flu MetroCast</Title>
      </Group>
    ),
    buttonLabel: "About MetroCast",
    content: (
      <>
        <p>
          Data for the RespiLens Flu Metrocast view is retrieved from the Flu
          MetroCast Hub, which is a collaborative modeling project that collects
          and shares weekly probabilistic forecasts of influenza activity at the
          metropolitan level in the United States. The hub is run by{" "}
          <a
            href="https://epiengage.org/"
            target="_blank"
            rel="noopener noreferrer"
          >
            epiENGAGE
          </a>{" "}
          – an{" "}
          <a
            href={INSIGHT_NET.cdcUrl}
            target="_blank"
            rel="noopener noreferrer"
          >
            Insight Net
          </a>{" "}
          Center for Implementation within the U.S. Centers for Disease Control
          and Prevention (CDC)’s{" "}
          <a href={CFA.url} target="_blank" rel="noopener noreferrer">
            Center for Forecasting and Outbreak Analytics
          </a>{" "}
          (CFA).
        </p>
        <p>
          For more info and attribution on the Flu MetroCast Hub, please visit
          their{" "}
          <a
            href="https://reichlab.io/metrocast-dashboard/"
            target="_blank"
            rel="noopener noreferrer"
          >
            site
          </a>
          , or visit their{" "}
          <a
            href="https://reichlab.io/metrocast-dashboard/forecast.html?as_of=2026-01-24&interval=95%25&target_var=ILI+ED+visits+pct&xaxis_range=2025-08-01&xaxis_range=2026-07-01&yaxis_range=0.5955774343586175&yaxis_range=11.579180135033756&model=epiENGAGE-ensemble_mean&location=nyc"
            target="_blank"
            rel="noopener noreferrer"
          >
            visualization dashboard
          </a>{" "}
          to engage with their original visualization scheme.
        </p>
        <div>
          <Title order={4} mb="xs">
            Forecasts
          </Title>
          <p>
            Forecasting teams submit probabilistic forecasts of targets every
            week of the flu season. RespiLens displays the 50%, 80%, and 95%
            prediction intervals for each model's forecast for a chosen date,
            shown as shaded bands.
          </p>
        </div>
      </>
    ),
  },
  nhsnall: {
    title: (
      <Group gap="sm">
        <Title order={4}>National Healthcare Safety Network (NHSN)</Title>
      </Group>
    ),
    buttonLabel: "About NHSN Data",
    content: (
      <>
        <p>
          Data for the RespiLens NHSN view comes from the CDC's{" "}
          <a
            href="https://data.cdc.gov/Public-Health-Surveillance/Weekly-Hospital-Respiratory-Data-HRD-Metrics-by-Ju/ua7e-t2fy/about_data"
            target="_blank"
            rel="noopener noreferrer"
          >
            National Healthcare Safety Network
          </a>{" "}
          weekly "Hospital Respiratory Data" (HRD) dataset. This dataset
          represents metrics aggregated to national and state/territory levels
          beginning in August 2020.
        </p>
        <div>
          <Title order={4} mb="xs">
            Columns
          </Title>
          <p>
            The NHSN dataset contains ~300 columns for plotting data with a
            variety of scales, including hospitalization admission counts,
            percent of admissions by pathogen, hospitalization rates per 100k,
            raw bed capacity numbers, bed capacity percents, and absolute
            percentage of change. On RespiLens, you can use the timeseries unit
            selector to switch between data scales and view similar columns on
            the same plot.
          </p>
        </div>
      </>
    ),
  },
  nsspall: {
    title: (
      <Group gap="sm">
        <Title order={4}>National Syndromic Surveillance Program (NSSP)</Title>
      </Group>
    ),
    buttonLabel: "About NSSP Data",
    content: (
      <>
        <p>
          Data for the RespiLens NSSP view comes from the CDC's{" "}
          <a
            href="https://www.cdc.gov/nssp/index.html"
            target="_blank"
            rel="noopener noreferrer"
          >
            National Syndromic Surveillance Program,
          </a>{" "}
          which integrates data from many sources to help consolidate complete,
          accurate, and timely health data. Syndromic surveillance is a
          collaborative effort among local and state health departments, CDC,
          and partners.
        </p>
        <div>
          <Title order={4} mb="xs">
            Data
          </Title>
          <p>
            RespiLens' display of NSSP data shows the percent of emergency
            department visits attributable to RSV, COVID-19, and influenza
            across 50 states + Washington D.C.; where 25 states have
            county-level visualization.
          </p>
        </div>
      </>
    ),
  },
};

// A source's About window content, title and short name (for "From ...")
const ABOUT_EVALUATION = (
  <>
    <p>
      How close each model's weekly forecasts came to the values reported later.
      The method is that of CDC's{" "}
      <a
        href="https://www.cdc.gov/flu-forecasting/evaluation/2025-2026-report.html"
        target="_blank"
        rel="noopener noreferrer"
      >
        FluSight evaluations
      </a>
      : forecasts are grouped by the date they were made, every submitted
      quantile is scored, and averages over all states include DC and Puerto
      Rico but not the national forecast. CDC ranks models by their relative WIS
      on the log of admissions. Iowa's flu ED visits are left out in 2026–27, as
      in CDC's report.
    </p>
    <p>
      MetroCast models send samples since 2026–27: their quantiles are scored.
      Models that forecast the full season are scored on the weeks reported so
      far, relative to the hub's long-term ensemble since no baseline goes past
      4 weeks.
    </p>
    <p>
      Scores use the latest reported values, so they can change when past weeks
      are revised, and differ slightly from published tables.
    </p>
  </>
);

export const getChartAbout = (key, isEvaluation = false) => {
  const config = ABOUT_HUBS[key];
  return (
    config && {
      title: isEvaluation ? (
        <Title order={4}>Model evaluation</Title>
      ) : (
        config.title
      ),
      content: isEvaluation ? ABOUT_EVALUATION : config.content,
      sourceLabel: config.buttonLabel.replace(/^About\s+/, ""),
    }
  );
};
