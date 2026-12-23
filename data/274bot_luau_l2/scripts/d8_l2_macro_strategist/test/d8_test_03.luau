manifest {
    apiVersion = 2,
    name = "Quest-Prep Multi-Resource Strategist",
    version = "1.0.0",
    author = "quest-macro",
    description = "Audits Dragon Slayer state and stats, plans and procures multi-item supplies, and runs combat warm-up.",
    category = "Strategist",
    tags = { "l2", "quests", "procurement", "combat" },
    settings = {
        quest = { type = "string", default = "Dragon Slayer", label = "Target quest" },
        shopKeeper = { type = "string", default = "Shop keeper", label = "Shop keeper" },
    },
    capabilities = {},
}

local MANIFEST_SUPPLIES = {
    { item = "Shark", target = 6 },
    { item = "Prayer potion(4)", target = 2 },
    { item = "Rope", target = 1 },
}

local phase = "QUEST_AUDIT"
local qColour = "unknown"
local procured = 0
local warmupOutcome = "pending"

return {
    tick = function(api: Api)
        local q = api.settings.str("quest", "Dragon Slayer")
        local st = api.questStatus(q)
        qColour = if st.ok and st.status ~= nil then st.status else "unknown"
        local qp = api.questProgress(q)
        if qp.kind == "done" and qp.value ~= nil and qp.value.row ~= nil then
            qColour = qp.value.row.colour
        end

        phase = "STAT_AUDIT"
        local def = api.stat("Defence")
        local crf = api.stat("Crafting")
        if def == nil or crf == nil or def.base < 40 or crf.base < 32 then
            api.stop("Quest skill prerequisites not met")
        end

        for _, req in ipairs(MANIFEST_SUPPLIES) do
            local deficit = math.max(0, req.target - api.inventory.count(req.item))
            if deficit > 0 then
                phase = "PLAN_" .. req.item
                local plan = api.can_acquire(req.item, deficit, { method = "auto" })
                if plan.ok then
                    phase = "ACQ_" .. req.item
                    local r = api.acquire(req.item, deficit, { method = "auto" })
                    if r.ok then procured += deficit end
                end
            end
        end

        phase = "SHOP_EXTRA"
        api.shop.buy({ keeper = api.settings.str("shopKeeper", "Shop keeper"), item = "Lobster", quantity = 2 })

        phase = "COMBAT_WARMUP"
        local f = api.combat.fight({
            target = { npc = "Hill Giant" },
            style = "melee",
            food = true,
            prayer = true,
            budgetTicks = 60,
        })
        warmupOutcome = f.kind
        phase = "READY"
        api.stop("Quest-prep complete for " .. q)
    end,
    onPaint = function(ctx: PaintContext)
        ctx.fillStyle = "rgba(15, 23, 42, 0.92)"
        ctx:fillRect(10, 10, 276, 80)
        ctx.font = "12px sans-serif"
        ctx.fillStyle = "#fbbf24"
        ctx:fillText("Quest-Prep Board [" .. phase .. "]", 18, 28)
        ctx.font = "11px monospace"
        ctx.fillStyle = "#e2e8f0"
        ctx:fillText("Status: " .. qColour .. " | Procured: " .. tostring(procured), 18, 50)
        ctx:fillText("Warm-up fight: " .. warmupOutcome, 18, 68)
    end,
    onStop = function(reason: string)
        api.log("Quest-Prep stopped:", reason, "procured=" .. tostring(procured), "warmup=" .. warmupOutcome)
    end,
}
