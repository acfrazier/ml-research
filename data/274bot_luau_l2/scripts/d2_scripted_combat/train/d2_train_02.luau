manifest {
    apiVersion = 2,
    name = "Varrock Guards Defence",
    version = "1.0.0",
    author = "bob",
    description = "Trains Defence on Varrock Guards with lowestHealth targeting and tick budgets.",
    category = "Combat",
    tags = { "melee", "defence", "guards" },
    settings = {
        goal_defence = { type = "number", default = 75, min = 1, max = 99, label = "Goal Defence" },
    },
    capabilities = {},
}

return {
    tick = function(api: Api)
        local def = api.stat("defence")
        local goal = math.floor(api.settings.num("goal_defence", 75))
        if def and def.base >= goal then
            api.stop("Reached Defence goal " .. goal)
        end
        local res = api.combat.fight({
            target = { npc = "Guard" },
            pick = "lowestHealth",
            radius = 12,
            lostRadius = 18,
            style = "melee",
            meleeMode = "defensive",
            food = true,
            budgetTicks = 120,
        })
        if res.kind == "done" and res.value and res.value.report then
            local r = res.value.report
            api.log("Guard fight:", r["end"], "swings:", r.swings, "dmg:", r.damageTaken)
        elseif res.kind == "refused" then
            api.stop("Combat refused: " .. tostring(res.reason))
        end
        api.wait()
    end,
}
