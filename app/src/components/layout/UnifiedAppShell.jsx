import { AppShell, Burger, Group, Overlay } from "@mantine/core";
import { useDisclosure, useMediaQuery, useReducedMotion } from "@mantine/hooks";
import { useLocation } from "react-router-dom";
import Snowfall from "react-snowfall";
import SidebarNav, { BrandLink } from "./SidebarNav";
import ChristmasLights from "./ChristmasLights";
import { isForecastPathname } from "../../utils/forecastRoutes";
import SiteFooter from "../SiteFooter";

// Sidebar-only shell: all navigation (site sections, the forecast datasets
// and views, About) lives in the sidebar. Phones get a slim bar with a
// burger that opens the same sidebar as a drawer.
const UnifiedAppShell = ({ children }) => {
  const [mobileOpened, { toggle: toggleMobile, close: closeMobile }] =
    useDisclosure();
  // Mantine's "sm" breakpoint (48em): below it the sidebar becomes a drawer
  const reducedMotion = useReducedMotion(true);
  const isMobile = useMediaQuery("(max-width: 48em)");
  // About carries the full acknowledgment instead
  const { pathname } = useLocation();
  const showFooter = pathname.replace(/\/+$/, "") !== "/about";

  return (
    <AppShell
      header={{ height: 52, collapsed: !isMobile }}
      navbar={{
        width: 218,
        breakpoint: "sm",
        collapsed: { mobile: !mobileOpened, desktop: false },
      }}
      padding={0}
    >
      {!reducedMotion && (
        <Snowfall
          color="#dee4fd"
          snowflakeCount={isMobile ? 50 : 150}
          radius={[0.9, 2.5]}
          style={{
            position: "fixed",
            inset: 0,
            width: "100%",
            height: "100%",
            zIndex: 90,
            pointerEvents: "none",
          }}
        />
      )}
      <AppShell.Header
        px="md"
        withBorder={false}
        className="respilens-shell-header"
      >
        <Group h="100%" gap="sm" wrap="nowrap">
          <Burger
            opened={mobileOpened}
            onClick={toggleMobile}
            size="sm"
            aria-label="Open navigation"
          />
          <BrandLink onNavigate={closeMobile} />
        </Group>
      </AppShell.Header>

      <AppShell.Navbar
        px="sm"
        py="md"
        withBorder={false}
        className="respilens-shell-navbar"
        style={{ overflow: "auto", display: "flex", flexDirection: "column" }}
      >
        <SidebarNav onNavigate={closeMobile} />
      </AppShell.Navbar>

      {isMobile && mobileOpened && (
        // Tapping the page beside the narrow drawer closes it
        <Overlay
          fixed
          color="#0f172a"
          backgroundOpacity={0.3}
          zIndex={99}
          onClick={closeMobile}
        />
      )}

      {/* Main fills the window; the page takes the room above the footer,
          so on short pages the footer still sits at the bottom */}
      <AppShell.Main style={{ display: "flex", flexDirection: "column" }}>
        <div style={{ flex: 1, minWidth: 0 }}>
          {/* Forecast views place the strand below their announcements. */}
          {!isForecastPathname(pathname) && <ChristmasLights />}
          {children}
        </div>
        {showFooter && <SiteFooter />}
      </AppShell.Main>
    </AppShell>
  );
};

export default UnifiedAppShell;
