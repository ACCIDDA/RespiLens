import { Link } from "react-router-dom";
import { onPlainClick } from "../utils/linkClick";
import { useMemo, useState } from "react";
import { geoAlbersUsa, geoMercator, geoPath } from "d3-geo";
import { NSSP_MAP_COLORS } from "../utils/nsspMap";

const MAP_WIDTH = 960;
const MAP_PADDING = {
  usa: 24,
  state: 72,
};
const HOVER_OUTLINE = "#fff";
const HOVER_OUTLINE_WIDTH = 2.5;
const HOVER_GLOW = "drop-shadow(0 0 3px rgb(255 255 255 / 90%))";
const MAP_LABEL_FONT = { fontSize: 15, fontWeight: 700 };

// `displayHeight`: a CSS height to fit the map into (it keeps its aspect
// ratio, centred); by default it takes its natural height at full width
// `featureInsets`: projection extents in SVG coordinates, keyed by feature key
const NSSPGeoMap = ({
  featureCollection,
  height,
  displayHeight = "auto",
  projectionKind,
  featureInsets,
  onFeatureClick,
  getFeatureUrl,
  isFeatureClickable,
  getFeatureKey,
  getFeatureLabel,
  getFeatureFill,
  getFeatureCallout,
  glowOnHover = false,
}) => {
  // Comparison maps select a row locally. Navigation maps also have a URL.
  const featureProps = (feature, isClickable) => {
    if (!isClickable) return {};
    const activate = () => onFeatureClick(feature);
    const to = getFeatureUrl?.(feature);
    return {
      ...(to
        ? { to, onClick: onPlainClick(activate) }
        : { role: "button", onClick: activate }),
      tabIndex: 0,
      onKeyDown: (event) => {
        if (event.key === " " || (!to && event.key === "Enter")) {
          event.preventDefault();
          activate();
        }
      },
    };
  };

  const [activeCalloutKey, setActiveCalloutKey] = useState(null);
  const [hoveredFeatureKey, setHoveredFeatureKey] = useState(null);
  const pathGenerator = useMemo(() => {
    if (!featureCollection?.features?.length) {
      return null;
    }

    const projection =
      projectionKind === "usa" ? geoAlbersUsa() : geoMercator();
    const padding = MAP_PADDING[projectionKind] ?? MAP_PADDING.state;
    projection.fitExtent(
      [
        [padding, padding],
        [MAP_WIDTH - padding, height - padding],
      ],
      featureCollection,
    );

    return geoPath(projection);
  }, [featureCollection, height, projectionKind]);

  const featurePaths = useMemo(() => {
    if (!pathGenerator) return [];

    return featureCollection.features.map((feature) => {
      const key = getFeatureKey(feature);
      const inset = featureInsets?.[key];
      const project = inset
        ? geoPath(geoMercator().fitExtent(inset, feature))
        : pathGenerator;
      return { feature, key, inset, project, pathData: project(feature) };
    });
  }, [featureCollection, featureInsets, getFeatureKey, pathGenerator]);

  const featureCallouts = useMemo(() => {
    if (!getFeatureCallout) {
      return [];
    }

    return featurePaths.flatMap(({ feature, key, project }) => {
      const callout = getFeatureCallout(feature);
      if (!callout) {
        return [];
      }

      const [originX, originY] = project.centroid(feature);
      if (!Number.isFinite(originX) || !Number.isFinite(originY)) {
        return [];
      }

      const [offsetX = 0, offsetY = 0] = callout.offset || [];
      return [
        {
          ...callout,
          feature,
          key,
          originX,
          originY,
          x: originX + offsetX,
          y: originY + offsetY,
        },
      ];
    });
  }, [featurePaths, getFeatureCallout]);

  if (!featureCollection?.features?.length || !pathGenerator) {
    return null;
  }

  const glowingKey = hoveredFeatureKey ?? activeCalloutKey;
  const glowingPath =
    glowOnHover && glowingKey != null
      ? featurePaths.find(({ key }) => key === glowingKey)?.pathData
      : null;

  return (
    <svg
      viewBox={`0 0 ${MAP_WIDTH} ${height}`}
      style={{ width: "100%", height: displayHeight, display: "block" }}
      role={featureInsets ? "group" : "img"}
      aria-label="Interactive geographic map"
    >
      {featurePaths.map(({ feature, key, inset, pathData }) => {
        if (!pathData) {
          return null;
        }

        const label = getFeatureLabel(feature);
        const isClickable = isFeatureClickable
          ? isFeatureClickable(feature)
          : true;
        const cursor = isClickable ? "pointer" : "not-allowed";
        const isInsetHovered = inset && hoveredFeatureKey === key;
        const props = featureProps(feature, isClickable);
        const Feature = props.to ? Link : "g";
        const shape = (
          <path
            key={key}
            data-feature-key={key}
            d={pathData}
            fill={
              activeCalloutKey === key || isInsetHovered
                ? NSSP_MAP_COLORS.hover
                : getFeatureFill(feature)
            }
            stroke={NSSP_MAP_COLORS.outline}
            strokeWidth={0.8}
            style={{ cursor, transition: "fill 150ms ease" }}
            onClick={inset || props.to ? undefined : props.onClick}
            onMouseEnter={
              inset
                ? undefined
                : (event) => {
                    if (isClickable) {
                      event.currentTarget.style.fill = NSSP_MAP_COLORS.hover;
                      if (glowOnHover) setHoveredFeatureKey(key);
                    }
                  }
            }
            onMouseLeave={
              inset
                ? undefined
                : (event) => {
                    // Clear the inline fill so the data can drive it again.
                    event.currentTarget.style.fill = "";
                    if (glowOnHover) setHoveredFeatureKey(null);
                  }
            }
          >
            <title>{label}</title>
          </path>
        );

        if (!inset) {
          return props.to ? (
            <Link key={key} {...props} aria-label={label}>
              {shape}
            </Link>
          ) : (
            shape
          );
        }

        const [[left, top], [right, bottom]] = inset;
        return (
          <Feature
            key={key}
            {...props}
            aria-label={label}
            style={{ cursor, color: "inherit", textDecoration: "none" }}
            onMouseEnter={() => {
              if (isClickable) setHoveredFeatureKey(key);
            }}
            onMouseLeave={() => setHoveredFeatureKey(null)}
            onFocus={() => {
              if (isClickable) setActiveCalloutKey(key);
            }}
            onBlur={() => setActiveCalloutKey(null)}
          >
            <rect
              x={left - 6}
              y={top - 4}
              width={right - left + 12}
              height={bottom - top + 32}
              fill="transparent"
            />
            {shape}
            <text
              x={(left + right) / 2}
              y={bottom + 16}
              textAnchor="middle"
              fill="currentColor"
              {...MAP_LABEL_FONT}
              pointerEvents="none"
            >
              {feature.properties.NAME}
            </text>
          </Feature>
        );
      })}

      {glowingPath && (
        // Keep the glow above adjacent borders and out of the hit area.
        <path
          d={glowingPath}
          fill="none"
          stroke={HOVER_OUTLINE}
          strokeWidth={HOVER_OUTLINE_WIDTH}
          strokeLinejoin="round"
          vectorEffect="non-scaling-stroke"
          pointerEvents="none"
          aria-hidden="true"
          style={{ filter: HOVER_GLOW }}
        />
      )}

      {featureCallouts.map(
        // `color`: an optional fill for the label (white text on it)
        ({
          feature,
          key,
          label,
          color,
          hideInExport,
          originX,
          originY,
          x,
          y,
        }) => {
          const featureLabel = getFeatureLabel(feature);
          const isClickable = isFeatureClickable
            ? isFeatureClickable(feature)
            : true;
          const isActive = activeCalloutKey === key;
          const isGlowing = glowOnHover && isActive;
          const fill = isActive
            ? NSSP_MAP_COLORS.hover
            : getFeatureFill(feature);

          const props = featureProps(feature, isClickable);
          const Feature = props.to ? Link : "g";

          return (
            <Feature
              key={`callout-${key}`}
              {...props}
              data-feature-callout={key}
              data-hide-in-export={hideInExport || undefined}
              aria-label={featureLabel}
              aria-disabled={!isClickable || undefined}
              style={{ cursor: isClickable ? "pointer" : "not-allowed" }}
              onMouseEnter={() => {
                if (isClickable) {
                  setActiveCalloutKey(key);
                }
              }}
              onMouseLeave={() => setActiveCalloutKey(null)}
              onFocus={() => {
                if (isClickable) {
                  setActiveCalloutKey(key);
                }
              }}
              onBlur={() => setActiveCalloutKey(null)}
            >
              <title>{featureLabel}</title>
              <line
                x1={originX}
                y1={originY}
                x2={x - 23}
                y2={y}
                stroke={NSSP_MAP_COLORS.outline}
                strokeWidth={1.5}
                vectorEffect="non-scaling-stroke"
              />
              <circle
                cx={originX}
                cy={originY}
                r={3.5}
                fill={fill}
                stroke={NSSP_MAP_COLORS.outline}
                strokeWidth={1.5}
                vectorEffect="non-scaling-stroke"
              />
              <rect
                x={x - 23}
                y={y - 16}
                width={46}
                height={32}
                rx={16}
                fill={color ?? fill}
                stroke={
                  isGlowing ? HOVER_OUTLINE : (color ?? NSSP_MAP_COLORS.outline)
                }
                strokeWidth={isGlowing ? HOVER_OUTLINE_WIDTH : 1.5}
                vectorEffect="non-scaling-stroke"
                style={{
                  transition: "fill 150ms ease",
                  filter: isGlowing ? HOVER_GLOW : undefined,
                }}
              />
              <text
                x={x}
                y={y}
                dy="0.35em"
                textAnchor="middle"
                fill={color ? "#ffffff" : "#172033"}
                {...MAP_LABEL_FONT}
                pointerEvents="none"
              >
                {label}
              </text>
            </Feature>
          );
        },
      )}
    </svg>
  );
};

export default NSSPGeoMap;
