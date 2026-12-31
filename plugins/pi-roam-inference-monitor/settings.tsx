import { Button, Field, Input, Stack, Text } from "@earendil-works/elanor-react";
import { ErrorLine, type ThingSettingsProps, useAction, useMessages } from "@earendil-works/pi-roam/v1/web";
import { useState } from "react";
import type { MonitorKind } from "./contract.ts";
import { messages } from "./messages.ts";

export const SETTINGS_READ = ["url", "api-key"] as const;

export function MonitorSettings({ held, readOnly }: ThingSettingsProps<typeof MonitorKind, typeof SETTINGS_READ>) {
	const { url, "api-key": initialApiKey } = held.data;
	const edit = readOnly ? undefined : held.can.write;
	const action = useAction(held);
	const { t } = useMessages(messages);
	const [draft, setDraft] = useState({ url, apiKey: initialApiKey });
	const save = async () => {
		if (!edit || action.pending) return;
		await action.run((ctx) => edit.configure({ url: draft.url, apiKey: draft.apiKey }, ctx));
	};
	return (
		<Stack gap="medium" data-inference-monitor-settings="">
			<Stack gap="xSmall">
				<Text>{t("autosave")}</Text>
				<ErrorLine text={action.error ?? undefined} />
			</Stack>
			<Field.Root name="url">
				<Field.Label>{t("endpoint")}</Field.Label>
				<Input
					aria-label={t("endpoint")}
					value={draft.url}
					onChange={(event) => setDraft({ url: event.currentTarget.value, apiKey: draft.apiKey })}
					readOnly={!edit || action.pending}
					autoComplete="off"
					spellCheck={false}
				/>
				<Field.Description>{t("endpointHelp")}</Field.Description>
			</Field.Root>
			<Field.Root name="apiKey">
				<Field.Label>{t("apiKey")}</Field.Label>
				<Input
					aria-label={t("apiKey")}
					type="password"
					value={draft.apiKey}
					onChange={(event) => setDraft({ url: draft.url, apiKey: event.currentTarget.value })}
					readOnly={!edit || action.pending}
					autoComplete="off"
					spellCheck={false}
				/>
				<Field.Description>{t("apiKeyHelp")}</Field.Description>
			</Field.Root>
			{edit ? (
				<Stack align="end">
					<Button data-inference-monitor-save pending={action.pending} onClick={() => void save()}>
						{t("save")}
					</Button>
				</Stack>
			) : (
				<Text>{t("monitorSettings")}</Text>
			)}
		</Stack>
	);
}
