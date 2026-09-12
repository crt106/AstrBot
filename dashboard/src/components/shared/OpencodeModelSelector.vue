<template>
  <div class="d-flex align-center gap-2">
    <v-combobox
      :model-value="currentValue"
      :items="items"
      :loading="loading"
      @update:model-value="onUpdate"
      item-title="title"
      item-value="value"
      :persistent-placeholder="true"
      density="compact"
      variant="outlined"
      class="config-field flex-grow-1"
      hide-details
      clearable
      :placeholder="tm('opencodeModelSelector.placeholder')"
    ></v-combobox>
    <v-btn
      icon
      size="small"
      variant="tonal"
      color="primary"
      :loading="loading"
      @click="load(true)"
      :title="tm('opencodeModelSelector.refresh')"
    >
      <v-icon>mdi-refresh</v-icon>
    </v-btn>
  </div>
</template>

<script setup lang="ts">
import { computed, onMounted, ref } from "vue";
import { agentRunnerApi, type OpencodeModelCatalog } from "@/api/v1";
import { useModuleI18n } from "@/i18n/composables";
import { useToast } from "@/utils/toast";

const CACHE_TTL_MS = 30_000;

let cache: { catalog: OpencodeModelCatalog; at: number } | null = null;

const props = defineProps({
  modelValue: {
    type: [String, Object],
    default: "",
  },
});

const emit = defineEmits<{
  "update:modelValue": [value: string];
}>();

const { tm } = useModuleI18n("core.shared");
const { error: toastError } = useToast();

const catalog = ref<OpencodeModelCatalog>({ providers: [], default: {} });
const loading = ref(false);

// Vuetify's combobox generic wants the item shape; the config value is always
// a plain string, so bridge the two without fighting the template checker.
// eslint-disable-next-line @typescript-eslint/no-explicit-any
const currentValue = computed<any>(() => props.modelValue ?? "");

function emitUpdate(value: string) {
  emit("update:modelValue", value ?? "");
}

function onUpdate(value: string | Record<string, unknown> | null) {
  // Free-typed text arrives as a string; picking an entry resolves to its
  // `value` through item-value, but guard against raw objects anyway.
  if (value && typeof value === "object") {
    emitUpdate(String((value as Record<string, unknown>).value ?? ""));
  } else {
    emitUpdate(String(value ?? ""));
  }
}

const items = computed(() => {
  const result: Array<{
    title: string;
    value: string;
  }> = [];
  for (const provider of catalog.value.providers || []) {
    const defaultModel = catalog.value.default?.[provider.id] || "";
    for (const model of provider.models || []) {
      const modelRef = `${provider.id}/${model.id}`;
      const suffixes: string[] = [];
      if (model.name && model.name !== model.id) {
        suffixes.push(model.name);
      }
      if (defaultModel && defaultModel === model.id) {
        suffixes.push(tm("opencodeModelSelector.defaultTag"));
      }
      result.push({
        title: suffixes.length
          ? `${modelRef}（${suffixes.join(" · ")}）`
          : modelRef,
        value: modelRef,
      });
    }
  }
  return result;
});

async function load(force = false) {
  if (!force && cache && Date.now() - cache.at < CACHE_TTL_MS) {
    catalog.value = cache.catalog;
    return;
  }
  loading.value = true;
  try {
    const response = await agentRunnerApi.listOpencodeModels();
    const payload = (response.data?.data || {}) as OpencodeModelCatalog;
    cache = { catalog: payload, at: Date.now() };
    catalog.value = payload;
  } catch (error) {
    const detail = error instanceof Error ? error.message : String(error);
    toastError(`${tm("opencodeModelSelector.loadFailed")}: ${detail}`);
  } finally {
    loading.value = false;
  }
}

onMounted(() => load(false));
</script>
