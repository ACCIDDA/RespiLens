import { useId } from "react";
import styles from "./ChristmasLights.module.css";

const colors = ["#ff4242", "#18ba68", "#ffbd16", "#338aff"];

export default function ChristmasLights() {
  const id = useId();
  return (
    <svg aria-hidden="true" className={styles.strand}>
      <defs>
        <pattern id={id} width="256" height="32" patternUnits="userSpaceOnUse">
          <path
            d="M0 2 Q128 22 256 2"
            fill="none"
            stroke="#245943"
            strokeWidth="1.6"
          />
          {[4, 8, 11, 12, 12, 11, 8, 4].map((y, i) => (
            <g
              key={i}
              transform={`translate(${16 + i * 32} ${y}) rotate(${(i - 3.5) * 4})`}
            >
              <rect
                x="-2.5"
                y="-1"
                width="5"
                height="5"
                rx="1"
                fill="#245943"
              />
              <ellipse
                cy="8"
                rx="4.5"
                ry="6"
                fill="currentColor"
                className={styles.bulb}
                style={{
                  color: colors[i % colors.length],
                  animationDelay: `-${i * 0.9}s`,
                }}
              />
            </g>
          ))}
        </pattern>
      </defs>
      <rect width="100%" height="100%" fill={`url(#${id})`} />
    </svg>
  );
}
