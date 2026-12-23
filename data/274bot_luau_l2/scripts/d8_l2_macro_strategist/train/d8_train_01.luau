manifest {
    apiVersion = 2,
    name = "Mining Ladder Macro Strategist",
    version = "1.0.0",
    author = "l2-strategist",
    description = "Audits Mining level, verifies and acquires supplies, then runs banked Mining sessions.",
    category = "Strategist",
    tags = { "l2", "mining", "gathering", "macro" },
    settings = {
        targetLevel = { type = "number", default = 70, min = 1, max = 99, label = "Target Mining level" },
        foodTarget = { type = "number", default = 6, min = 0, max = 20, label = "Backup Lobsters" },
    },
    capabilities = {},
}

local phase = "AUDIT"
local miningLvl = 0
local totalYielded = 0
local totalXp = 0

return {
    tick = function(api: Api)
        local goal = api.settings.num("targetLevel", 70)
        local st = api.stat("Mining")
        miningLvl = if st ~= nil then st.base else 0
        if miningLvl >= goal then
            phase = "COMPLETE"
            api.stop("Reached Mining target " .. tostring(goal))
        end

        phase = "FEASIBILITY"
        local foodNeed = math.max(0, api.settings.num("foodTarget", 6) - api.inventory.count("Lobster"))
        if foodNeed > 0 then
            local plan = api.can_acquire("Lobster", foodNeed, { method = "auto" })
            if not plan.ok then
                api.stop("Cannot acquire food: " .. (plan.reason or plan.status))
            end
            phase = "ACQUIRE"
            local acq = api.acquire("Lobster", foodNeed, { method = "auto" })
            if not acq.ok then
                api.stop("Food acquisition failed: " .. (acq.reason or acq.status))
            end
        end

        phase = "GATHER"
        local out = api.gather.run({
            skill = "Mining",
            miningResources = { "Iron", "Coal" },
            targetPreference = "Best tier",
            disposition = "Bank",
            bank = "Nearest",
            buyTools = true,
            food = "Lobster",
            foodTarget = api.settings.num("foodTarget", 6),
        })
        if out.kind == "done" and out.value ~= nil and out.value.counts ~= nil then
            totalYielded += out.value.counts.yielded
            totalXp += out.value.counts.xp
        end
        phase = "CYCLE_DONE"
        api.log("Mining cycle complete:", "yielded=" .. tostring(totalYielded), "xp=" .. tostring(totalXp))
        api.stop("Mining macro cycle complete")
    end,
    onPaint = function(ctx: PaintContext)
        ctx.fillStyle = "rgba(15, 23, 42, 0.88)"
        ctx:fillRect(10, 10, 236, 74)
        ctx.font = "12px sans-serif"
        ctx.fillStyle = "#f59e0b"
        ctx:fillText("L2 Mining Strategist [" .. phase .. "]", 18, 28)
        ctx.font = "11px monospace"
        ctx.fillStyle = "#e2e8f0"
        ctx:fillText(string.format("Mining: L%d -> L%d", miningLvl, api.settings.num("targetLevel", 70)), 18, 48)
        ctx:fillText(string.format("Yielded: %d | XP: %d", totalYielded, totalXp), 18, 66)
    end,
    onStop = function(reason: string)
        api.log("Mining Strategist stopped:", reason, "phase=" .. phase, "xp=" .. tostring(totalXp))
    end,
}
