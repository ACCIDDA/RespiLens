// Who builds and funds RespiLens: names, links and logos, in one place for
// the About page header, its funding acknowledgment and the site footer.
//
// Insight Net logos come from InsightNet-US/Insight-Net-Resources
// (Communications/IN Logos): `symbol` is "IN logo basic no words"; `wordmark`
// is that symbol beside the name from "IN banner dark blue text no
// background". Insight Net is a CDC "theme", not a trademarked logo: keep the
// symbol next to the name or the funding text, never alone at a small size.
export const ACCIDDA = {
  name: "ACCIDDA",
  fullName:
    "Atlantic Coast Center for Infectious Disease Dynamics and Analytics",
  url: "https://www.accidda.org",
  logo: "/accidda-logo.png",
};

export const INSIGHT_NET = {
  name: "Insight Net",
  fullName: "National Outbreak Analytics & Disease Modeling Network",
  url: "https://insightnet.us",
  cdcUrl: "https://www.cdc.gov/insight-net/php/about/index.html",
  symbol: "/insight-net-logo.png",
  wordmark: "/insight-net-wordmark.png",
};

// The funder: ACCIDDA is an Insight Net center, funded by CDC's CFA
export const CFA = {
  name: "Center for Forecasting and Outbreak Analytics",
  url: "https://www.cdc.gov/forecast-outbreak-analytics/about/index.html",
  award: "CDC-RFA-FT-23-0069",
};

export const MAINTAINERS = [
  { name: "Emily Przykucki" },
  { name: "Joseph Lemaitre", url: "https://josephlemaitre.com" },
];
export const MAINTAINERS_AFFILIATION = "UNC Chapel Hill";

// Required with CDC-funded work
export const CDC_DISCLAIMER =
  "Its contents are solely the responsibility of the authors and do not necessarily represent the official views of the Centers for Disease Control and Prevention.";
