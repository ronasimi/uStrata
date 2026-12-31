import { defineFacet, Translations } from "@earendil-works/pi-roam/v1";
import { thingPage } from "@earendil-works/pi-roam/v1/web";
import type { SVGProps } from "react";
import { MonitorKind, MonitorView } from "./contract.ts";
import { messages } from "./messages.ts";
import { MONITOR_READ, MonitorView as MonitorScreen } from "./monitor-view.tsx";
import { MonitorSettings, SETTINGS_READ } from "./settings.tsx";

const GAUGE_PATH =
	"M429-358q23 22 57 20.5t50-25.5l208-309-309.16 208.26Q410-447 408-413.5t21 55.5Zm52-410q60 0 108 15.5t87 38.5l-69 45q-28-13-58.5-20t-67.5-7q-130.09 0-221.55 93.5Q168-509 168-384q0 38 5.5 62.5T191-264h577q13-33 18.5-60.5T792-384q0-42-11.5-84T747-545l43-65q35 48 54.5 106T864-386q0 51-8.5 89T828-227q-10 17-25.5 26t-34.5 9H192q-19 0-34.5-9T132-227q-19-32-27.5-70T96-386q0-79.72 30.5-149.36Q157-605 209-656.5T331.44-738q70.44-30 149.56-30Zm-1 279Z";

function GaugeIcon({ size = 20, ...props }: SVGProps<SVGSVGElement> & { size?: number }) {
	return (
		<svg
			xmlns="http://www.w3.org/2000/svg"
			width={props.width ?? size}
			height={props.height ?? size}
			viewBox="0 -960 960 960"
			fill="currentColor"
			aria-hidden="true"
			focusable="false"
			{...props}
		>
			<path d={GAUGE_PATH} />
		</svg>
	);
}

export default defineFacet((_host, self) => {
	thingPage(self, MonitorKind, {
		title: messages.message("kindTitle"),
		icon: GaugeIcon,
		configuration: true,
		views: [
			{
				id: MonitorView,
				title: messages.message("monitor"),
				area: "main",
				component: MonitorScreen,
				read: MONITOR_READ,
			},
		],
		settings: { component: MonitorSettings, read: SETTINGS_READ },
	});
	self.contribute(Translations, messages.translations);
});
