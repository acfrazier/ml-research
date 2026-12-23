manifest {
    apiVersion = 2,
    name = "Wilderness Anti-Crasher",
    version = "1.0.0",
    author = "bob",
    description = "Patrols low Wilderness and fights back against any NPC or player attacker with accurate ranged.",
    category = "Combat",
    tags = { "pvp", "ranged", "wilderness" },
    settings = {
        budget = { type = "number", default = 100, min = 30, max = 300, label = "Budget Ticks" },
    },
    capabilities = {},
}

return {
    tick = function(api: Api)
        local walkRes = api.walk.near(3120, 3545, 0, 3, {
            allow_wilderness = true,
            allowDangerZones = true,
        })
        if not walkRes.ok then
            api.stop("Could not reach patrol tile")
        end
        local res = api.combat.fight({
            target = { attackers = "any" },
            style = "ranged",
            rangedMode = "accurate",
            pvp = true,
            prayer = true,
            food = true,
            potions = true,
            budgetTicks = math.floor(api.settings.num("budget", 100)),
        })
        if res.kind == "done" and res.value and res.value.report then
            local r = res.value.report
            api.log("Anti-crasher:", r["end"], "pvpSource:", tostring(r.pvpSource))
        end
        api.wait()
    end,
}
