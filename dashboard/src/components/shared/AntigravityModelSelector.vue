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
      :placeholder="tm('antigravityModelSelector.placeholder')"
    ></v-combobox>
    <v-btn
      icon
      size="small"
      variant="tonal"
      color="primary"
      :loading="loading"
      @click="load(true)"
      :title="tm('antigravityModelSelector.refresh')"
    >
      <v-icon>mdi-refresh</v-icon>
    </v-btn>
  </div>
</template>

<script setup lang="ts">
import { computed, onMounted, ref } from 'vue';
import { agentRunnerApi, type AntigravityModelCatalog } from '@/api/v1';
import { useModuleI18n } from '@/i18n/composables';
import { useToast } from '@/utils/toast';

const CACHE_TTL_MS = 30_000;

let cache: { catalog: AntigravityModelCatalog; at: number } | null = null;

const props = defineProps({
  modelValue: {
    type: [String, Object],
    default: '',
  },
});

const emit = defineEmits<{
  'update:modelValue': [value: string];
}>();

const { tm } = useModuleI18n('core.shared');
const { error: toastError } = useToast();

const catalog = ref<AntigravityModelCatalog>({ models: [], default: '' });
const loading = ref(false);

// Vuetify's combobox generic wants the item shape; the config value is always
// a plain string, so bridge the two without fighting the template checker.
// eslint-disable-next-line @typescript-eslint/no-explicit-any
const currentValue = computed<any>(() => props.modelValue ?? '');

function onUpdate(value: string | Record<string, unknown> | null) {
  if (value && typeof value === 'object') {
    emit('update:modelValue', String((value as Record<string, unknown>).value ?? ''));
  } else {
    emit('update:modelValue', String(value ?? ''));
  }
}

const items = computed(() => {
  const models = catalog.value.models || [];
  const defaultModel = catalog.value.default || '';
  return models.map((slug) => ({
    title: slug === defaultModel ? `${slug}（${tm('antigravityModelSelector.defaultTag')}）` : slug,
    value: slug,
  }));
});

async function load(force = false) {
  if (!force && cache && Date.now() - cache.at < CACHE_TTL_MS) {
    catalog.value = cache.catalog;
    return;
  }
  loading.value = true;
  try {
    const response = await agentRunnerApi.listAntigravityModels();
    const payload = (response.data?.data || {}) as AntigravityModelCatalog;
    cache = { catalog: payload, at: Date.now() };
    catalog.value = payload;
  } catch (error) {
    const detail = error instanceof Error ? error.message : String(error);
    toastError(`${tm('antigravityModelSelector.loadFailed')}: ${detail}`);
  } finally {
    loading.value = false;
  }
}

onMounted(() => load(false));
</script>
