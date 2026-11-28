<script setup>
import { computed } from 'vue';
import { useModuleI18n } from '@/i18n/composables';

const props = defineProps({ trace: { type: Object, required: true }, compact: Boolean });
const { tm } = useModuleI18n('features/trace');
const status = computed(() => props.trace.reply_status || 'unknown');
const colors = { replied: 'success', not_replied: 'grey', failed: 'error', partial: 'warning', unknown: 'grey' };
</script>

<template>
  <div class="trace-outcome" :class="{ compact }">
    <div class="outcome-line">
      <v-chip size="x-small" :color="colors[status] || 'grey'" variant="tonal" :title="tm('deliveryHint')">
        {{ tm(`replyStatus.${status}`) }}
        <span v-if="trace.reply_count" class="ml-1">· {{ trace.reply_count }} {{ tm('messages') }}</span>
      </v-chip>
      <span v-if="trace.send_error_count" class="text-error">{{ tm('sendErrors') }} {{ trace.send_error_count }}</span>
      <span v-if="trace.outbound_count">{{ tm('otherSession') }} {{ trace.outbound_count }}</span>
      <span v-if="trace.reply_preview" class="outcome-preview" :title="trace.reply_preview">{{ trace.reply_preview }}</span>
      <span v-else-if="status === 'unknown' && !compact" class="outcome-preview">{{ tm('unknownHint') }}</span>
    </div>
    <div v-if="trace.decision_summary" class="outcome-reason" :title="trace.decision_summary">{{ trace.decision_summary }}</div>
  </div>
</template>

<style scoped>
.trace-outcome { min-width: 0; padding: 10px 16px; border-bottom: 1px solid rgba(var(--v-theme-on-surface), .08); }
.trace-outcome.compact { padding: 4px 0 0; border: 0; }
.outcome-line { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; font-size: 12px; }
.outcome-preview { color: rgba(var(--v-theme-on-surface), .75); overflow-wrap: anywhere; min-width: 0; }
.compact .outcome-preview { flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.outcome-reason { margin-top: 4px; font-size: 12px; color: rgba(var(--v-theme-on-surface), .6); overflow-wrap: anywhere; }
.compact .outcome-reason { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
</style>
