manifest {
    apiVersion = 2,
    name = "Slayer Supply-Then-Fight Manager",
    version = "1.0.0",
    author = "slayer-ops",
    description = "Procures food, walks to Hill Giants, runs native combat, and banks drops.",
    category = "Strategist",
    tags = { "l2", "slayer", "combat", "banking" },
    settings = {
        targetNpc = { type = "string", default = "Hill Giant", label = "Slayer NPC" },
        sharkCount = { type = "number", default = 8, min = 2, max = 20, label = "Sharks to carry" },
    },
    capabilities = {},
}

local phase = "AUDIT"
local kills = 0
local damageTaken = 0
local atkLvl = 0

return {
    tick = function(api: Api)
        local atk = api.stat("Attack")
        atkLvl = if atk ~= nil then atk.base else 0

        local need = math.max(0, api.settings.num("sharkCount", 8) - api.inventory.count("Shark"))
        if need > 0 then
            phase = "PLAN_FOOD"
            local plan = api.can_acquire("Shark", need, { method = "bank" })
            if not plan.ok then api.stop("No Shark supply: " .. (plan.reason or plan.status)) end
            phase = "FETCH_FOOD"
            api.acquire("Shark", need, { method = "bank" })
        end

        phase = "TRAVEL"
        local w = api.walk.near(3225, 3220, 0, 2)
        if not w.ok then api.stop("Could not reach slayer spot") end

        phase = "FIGHT"
        local out = api.combat.fight({
            target = { npc = api.settings.str("targetNpc", "Hill Giant") },
            pick = "nearest",
            style = "melee",
            meleeMode = "aggressive",
            food = true,
            prayer = true,
            budgetTicks = 80,
        })
        if out.kind == "done" and out.value ~= nil and out.value.report ~= nil then
            local rep = out.value.report
            if rep["end"] == "killed" then kills += 1 end
            damageTaken += rep.damageTaken
        end

        phase = "BANK_LOOT"
        local opened = api.bank.openNearest()
        if opened.status == "done" then
            api.bank.depositAll()
            api.bank.close()
        end
        phase = "DONE"
        api.stop("Slayer cycle complete")
    end,
    onPaint = function(ctx: PaintContext)
        ctx.fillStyle = "rgba(18, 20, 30, 0.88)"
        ctx:fillRect(10, 10, 250, 74)
        ctx.font = "12px sans-serif"
        ctx.fillStyle = "#facc15"
        ctx:fillText("Slayer Manager [" .. phase .. "]", 18, 28)
        ctx.font = "11px monospace"
        ctx.fillStyle = "#e2e8f0"
        ctx:fillText(string.format("Atk L%d | Kills:%d | Dmg:%d", atkLvl, kills, damageTaken), 18, 52)
    end,
    onStop = function(reason: string)
        api.log("Slayer Manager stopped:", reason, "kills=" .. tostring(kills), "dmg=" .. tostring(damageTaken))
    end,
}
